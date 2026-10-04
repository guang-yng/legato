#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

from PIL import Image, ImageFile
import torch
from transformers import GenerationConfig
from ultralytics import YOLO

# Make local modules importable when running from this folder.
SCRIPT_DIR = Path(__file__).resolve().parent
INFERENCE_DIR = SCRIPT_DIR.parent
LEGATO_DEV_DIR = INFERENCE_DIR / "legato-dev"
if str(LEGATO_DEV_DIR) not in sys.path:
    sys.path.insert(0, str(LEGATO_DEV_DIR))
if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

from legato.models import LegatoModel, LegatoSegmentProcessor
from utils.merge_abc import merge_abc

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


def sanitize_for_filename(path_str: str) -> str:
    s = path_str.replace(os.sep, "__")
    if os.altsep:
        s = s.replace(os.altsep, "__")
    for ch in [":", "\\", "/", "*", "?", '"', "<", ">", "|"]:
        s = s.replace(ch, "_")
    return s


def normalize_xyxy(b: Sequence[float]) -> List[int]:
    if len(b) != 4:
        raise ValueError(f"Invalid box (len!=4): {b}")
    x1, y1, x2, y2 = b
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def clip_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def process_image_single(
    full_path: str,
    orig_key: str,
    boxes: Sequence[Sequence[float]],
    out_root: str,
    shard_rel: str,
    png_compress: int,
    png_optimize: bool,
) -> Tuple[str, List[str], str]:
    """
    Returns: (original_key, [saved_segment_paths], warning_or_error_message_or_empty)
    """
    if not os.path.exists(full_path):
        return orig_key, [], f"WARNING: image not found: {full_path}"

    try:
        with Image.open(full_path) as im:
            im.load()
            w, h = im.size

            xyxy = [normalize_xyxy(b) for b in boxes]

            # Force each crop to full width [0, w-1], preserve y1..y2
            xyxy = [[0, y1, w - 1, y2] for (_, y1, _, y2) in xyxy]

            # Sort by vertical position
            order = sorted(range(len(xyxy)), key=lambda i: (xyxy[i][1], xyxy[i][3]))

            # Snap first segment to top=0 and last to bottom=h-1
            if order:
                top_i = order[0]
                xyxy[top_i][1] = 0
                bottom_i = max(order, key=lambda i: xyxy[i][3])
                xyxy[bottom_i][3] = h - 1

            saved_paths: List[str] = []
            base = sanitize_for_filename(orig_key)
            bucket_dir = os.path.join(out_root, shard_rel) if shard_rel else out_root
            os.makedirs(bucket_dir, exist_ok=True)

            for rank, idx in enumerate(order, start=1):
                x1, y1, x2, y2 = xyxy[idx]
                x1, y1, x2, y2 = clip_box(x1, y1, x2, y2, w, h)
                crop = im.crop((x1, y1, x2 + 1, y2 + 1))
                out_name = f"{base}_segment_{rank}.png"
                out_path = os.path.join(bucket_dir, out_name)
                crop.save(
                    out_path,
                    format="PNG",
                    compress_level=int(png_compress),
                    optimize=bool(png_optimize),
                )
                saved_paths.append(os.path.abspath(out_path))

        return orig_key, saved_paths, ""
    except Exception as e:
        return orig_key, [], f"ERROR processing {full_path}: {e}"


def render_pdf_as_vertical_image(pdf_path: str, out_dir: str, dpi: int) -> str:
    try:
        import fitz
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyMuPDF is required to render PDFs. Install it with `python -m pip install PyMuPDF`."
        ) from exc

    pdf = Path(pdf_path).resolve()
    output_dir = Path(out_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    page_images: List[Image.Image] = []
    scale = dpi / 72.0
    matrix = fitz.Matrix(scale, scale)

    with fitz.open(pdf) as document:
        for page in document:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            page_images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))

    if not page_images:
        raise ValueError(f"PDF has no pages: {pdf}")

    width = max(image.width for image in page_images)
    height = sum(image.height for image in page_images)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))

    top = 0
    for image in page_images:
        left = (width - image.width) // 2
        canvas.paste(image, (left, top))
        top += image.height
        image.close()

    output_name = f"{sanitize_for_filename(str(pdf.with_suffix('')))}_{dpi}dpi_vertical.png"
    output_path = output_dir / output_name
    canvas.save(output_path, format="PNG", compress_level=1)
    canvas.close()
    return str(output_path)


def segment_image(
    image_path: str,
    yolo_model_path: str,
    out_root: str,
    conf: float,
    imgsz: int,
    png_compress: int,
    png_optimize: bool,
    source_path: str = None,
) -> List[str]:
    image_path = os.path.abspath(image_path)
    naming_path = Path(source_path or image_path).resolve()
    image_key = naming_path.stem
    shard_rel = sanitize_for_filename(str(naming_path.parent))

    model = YOLO(yolo_model_path)
    yolo_out = model(image_path, conf=conf, imgsz=imgsz)[0]
    bboxes = yolo_out.boxes.xyxy.cpu().tolist()

    _, saved_paths, warn = process_image_single(
        image_path,
        image_key,
        bboxes,
        out_root=out_root,
        shard_rel=shard_rel,
        png_compress=png_compress,
        png_optimize=png_optimize,
    )
    if warn:
        print(warn, file=sys.stderr)
    return saved_paths


def load_legato(model_path: str, processor_path: str, device: str, fp16: bool):
    model = LegatoModel.from_pretrained(model_path)
    model = model.to(device)
    if fp16:
        if "cuda" not in device:
            print("WARNING: --fp16 set but CUDA not available; using full precision.", file=sys.stderr)
        else:
            model = model.half()
    processor = LegatoSegmentProcessor.from_pretrained(processor_path)
    return model, processor


def transcribe_segments(
    segment_paths: List[str],
    model: LegatoModel,
    processor: LegatoSegmentProcessor,
    device: str,
    beam_size: int,
    max_length: int,
    repetition_penalty: float = 1.1,
) -> Tuple[List[str], str]:
    generation_config = GenerationConfig(
        max_length=max_length,
        num_beams=beam_size,
        repetition_penalty=repetition_penalty,
    )

    predicted: List[str] = []
    for image_path in segment_paths:
        prefix = "".join(predicted)
        with Image.open(image_path) as img:
            inputs = processor(
                images=[img],
                prefixes=[prefix],
                return_tensors="pt",
                padding=True,
                truncation=True,
            )

        inputs.pop("token_type_ids", None)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                generation_config=generation_config,
                use_model_defaults=False,
            )

        generated_tokens = outputs[0][len(inputs["input_ids"][0]) :]
        predicted.append(processor.tokenizer.decode(generated_tokens, skip_special_tokens=True))

    try:
        merged_prediction = merge_abc(predicted)
    except Exception:
        merged_prediction = "".join(predicted)

    return predicted, merged_prediction


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified OMR inference: segment with YOLO, then transcribe with Legato."
    )
    parser.add_argument("--image_path", required=True, help="Path to a single input image or PDF")
    parser.add_argument(
        "--model_path",
        default="/gscratch/scrubbed/zhengbr/legato-segment-large-tokenizer/",
        help="Legato model path or HF ID",
    )
    parser.add_argument(
        "--processor_path",
        default=None,
        help="Legato processor path (defaults to model_path)",
    )
    parser.add_argument(
        "--yolo_model_path",
        default="/mmfs1/gscratch/ark/zhengbr/music_omr/data_generation/Segmentation/best.pt",
        help="YOLOv8 model path for line segmentation",
    )
    parser.add_argument("--segments_dir", default="./segments", help="Directory to save line segments")
    parser.add_argument("--yolo_conf", type=float, default=0.7, help="YOLO confidence threshold")
    parser.add_argument("--yolo_imgsz", type=int, default=640, help="YOLO inference image size")
    parser.add_argument("--pdf_dpi", type=int, default=300, help="Rendering DPI when image_path is a PDF")
    parser.add_argument(
        "--rendered_pdf_dir",
        default=None,
        help="Directory for the vertically concatenated PDF image. Defaults to <segments_dir>/rendered_pdfs.",
    )
    parser.add_argument("--beam_size", type=int, default=1, help="Beam size for generation (default: greedy)")
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.1,
        help="Repetition penalty for generation",
    )
    parser.add_argument("--max_length", type=int, default=2048, help="Max length for generation")
    parser.add_argument("--fp16", action="store_true", help="Use fp16 precision for inference")
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (e.g., cuda:0 or cpu). Defaults to cuda if available.",
    )
    parser.add_argument(
        "--output_path",
        default=None,
        help="Optional JSON output path (prints merged ABC to stdout regardless)",
    )

    args = parser.parse_args()

    image_path = os.path.abspath(args.image_path)
    if not os.path.exists(image_path):
        print(f"ERROR: image not found: {image_path}", file=sys.stderr)
        return 2
    if os.path.isdir(image_path):
        print(f"ERROR: expected an image file, got directory: {image_path}", file=sys.stderr)
        return 2

    if args.processor_path is None:
        args.processor_path = args.model_path

    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            print("ERROR: CUDA requested but not available.", file=sys.stderr)
            return 2

    segments_dir = os.path.abspath(args.segments_dir)
    model_image_path = image_path
    rendered_pdf_path = None

    if Path(image_path).suffix.lower() == ".pdf":
        rendered_pdf_dir = args.rendered_pdf_dir
        if rendered_pdf_dir is None:
            rendered_pdf_dir = os.path.join(segments_dir, "rendered_pdfs")
        try:
            model_image_path = render_pdf_as_vertical_image(
                pdf_path=image_path,
                out_dir=rendered_pdf_dir,
                dpi=args.pdf_dpi,
            )
        except Exception as exc:
            print(f"ERROR: failed to render PDF {image_path}: {exc}", file=sys.stderr)
            return 2
        rendered_pdf_path = model_image_path
        print(f"Rendered PDF to {rendered_pdf_path}", file=sys.stderr)

    segment_paths = segment_image(
        image_path=model_image_path,
        yolo_model_path=args.yolo_model_path,
        out_root=segments_dir,
        conf=args.yolo_conf,
        imgsz=args.yolo_imgsz,
        png_compress=1,
        png_optimize=False,
        source_path=image_path,
    )
    if not segment_paths:
        print("ERROR: no segments produced; check YOLO model or input image.", file=sys.stderr)
        return 2

    model, processor = load_legato(
        model_path=args.model_path,
        processor_path=args.processor_path,
        device=device,
        fp16=args.fp16,
    )

    segments_pred, merged_pred = transcribe_segments(
        segment_paths,
        model,
        processor,
        device=device,
        beam_size=args.beam_size,
        max_length=args.max_length,
        repetition_penalty=args.repetition_penalty,
    )

    if args.output_path:
        output_path = os.path.abspath(args.output_path)
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        payload = {
            "abc_transcription": merged_pred,
            "segments_transcription": segments_pred,
            "segment_paths": segment_paths,
        }
        if rendered_pdf_path is not None:
            payload["rendered_pdf_image_path"] = rendered_pdf_path
        with open(output_path, "w") as f:
            json.dump(payload, f)

    print(merged_pred)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

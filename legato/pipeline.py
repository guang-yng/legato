"""One-call transcription: YOLO line segmentation followed by Legato 2.

Legato 2 is two models. A detector finds the systems on a page, and the transcriber reads
each one conditioned on the ABC it has already produced for the systems above it. Both have
to agree on resolution, crop geometry and ordering, so getting them separately right is not
enough -- which is why they are packaged together here.

This is deliberately *not* a model class. ``LegatoModel.forward`` has to stay a plain
differentiable forward pass: the transcriber is trained on its own, and a forward that ran a
detector and an autoregressive loop could not be trained, would confuse Trainer and
accelerate, and would make ultralytics a hard dependency of anyone who only wants to read a
single system. The composition belongs one level up.

    from legato.pipeline import Legato2

    omr = Legato2.from_pretrained("guangyangmusic/legato-2")
    abc = omr("page.png")
    abc = omr("page.png", yolo_conf=0.5, beam_size=10)

The segmentation and transcription code below is the code that produced the published
numbers, moved here verbatim from the standalone inference script it used to live in. A
parity run confirmed that routing the same pages through this module reproduces that
script's segment images byte for byte and its ABC character for character.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
from PIL import Image, ImageFile
from transformers import GenerationConfig
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from legato.models import LegatoModel, LegatoSegmentProcessor  # noqa: E402
from utils.merge_abc import merge_abc  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

DEFAULT_SEGMENTER = "segmenter.pt"
DEFAULT_YOLO_CONF = 0.7
DEFAULT_YOLO_IMGSZ = 640
DEFAULT_BEAM_SIZE = 1
DEFAULT_REPETITION_PENALTY = 1.1
DEFAULT_MAX_LENGTH = 2048
DEFAULT_PDF_DPI = 200
# process_image_single writes the crops the transcriber reads; these settings decide the
# bytes it sees, so they are not free to change.
PNG_COMPRESS = 1
PNG_OPTIMIZE = False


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


class Legato2:
    """Detector plus transcriber, kept in step."""

    def __init__(self, model, processor, segmenter, device: str = "cpu",
                 yolo_conf: float = DEFAULT_YOLO_CONF, yolo_imgsz: int = DEFAULT_YOLO_IMGSZ,
                 beam_size: int = DEFAULT_BEAM_SIZE,
                 repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
                 max_length: int = DEFAULT_MAX_LENGTH):
        self.model = model
        self.processor = processor
        self.segmenter = segmenter
        self.device = device
        self.yolo_conf = yolo_conf
        self.yolo_imgsz = yolo_imgsz
        self.beam_size = beam_size
        self.repetition_penalty = repetition_penalty
        self.max_length = max_length

    # ---- loading -------------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, name_or_path: str, *, revision: Optional[str] = None,
                        segmenter: Optional[str] = None, processor_path: Optional[str] = None,
                        device: str = "cpu", fp16: bool = False,
                        cache_dir: Optional[str] = None, **kwargs):
        """Load from a local directory or a Hugging Face repository.

        There is no magic in the name: ``huggingface_hub.snapshot_download`` fetches the
        repository to the local cache and returns a path, after which this behaves exactly
        like loading from a directory. The repository is expected to hold the transcriber's
        usual files plus the detector weights, named ``segmenter.pt`` by default, so that a
        checkout pins both halves at once.
        """
        if os.path.isdir(name_or_path):
            root = name_or_path
        else:
            from huggingface_hub import snapshot_download
            root = snapshot_download(name_or_path, revision=revision, cache_dir=cache_dir)

        seg_path = segmenter or os.path.join(root, DEFAULT_SEGMENTER)
        if not os.path.exists(seg_path):
            raise FileNotFoundError(
                f"No segmentation weights at {seg_path}. Pass segmenter=... with the path to "
                f"the YOLO checkpoint, or add {DEFAULT_SEGMENTER} to {name_or_path}."
            )

        model, processor = load_legato(root, processor_path or root, device, fp16)
        return cls(model, processor, YOLO(seg_path), device=device, **kwargs)

    # ---- the two stages ------------------------------------------------------------

    def segment(self, image: Union[str, os.PathLike], out_dir: str,
                yolo_conf: Optional[float] = None,
                yolo_imgsz: Optional[int] = None) -> List[str]:
        """Detect the systems on a page and write them as images, top to bottom.

        The crops come from process_image_single, so the geometry -- full page width, first
        system snapped to the top edge, last to the bottom -- is the same as the standalone
        script's.
        """
        image_path = os.path.abspath(str(image))
        naming_path = Path(image_path).resolve()
        result = self.segmenter(
            image_path,
            conf=self.yolo_conf if yolo_conf is None else yolo_conf,
            imgsz=self.yolo_imgsz if yolo_imgsz is None else yolo_imgsz,
        )[0]
        boxes = result.boxes.xyxy.cpu().tolist()

        _, paths, warning = process_image_single(
            image_path,
            naming_path.stem,
            boxes,
            out_root=out_dir,
            shard_rel=sanitize_for_filename(str(naming_path.parent)),
            png_compress=PNG_COMPRESS,
            png_optimize=PNG_OPTIMIZE,
        )
        if warning:
            print(warning, file=sys.stderr)
        return paths

    def transcribe(self, segment_paths: Sequence[str], beam_size: Optional[int] = None,
                   repetition_penalty: Optional[float] = None,
                   max_length: Optional[int] = None) -> Tuple[List[str], str]:
        """Read the systems in order, each conditioned on the ABC produced so far."""
        return transcribe_segments(
            list(segment_paths),
            self.model,
            self.processor,
            device=self.device,
            beam_size=self.beam_size if beam_size is None else beam_size,
            max_length=self.max_length if max_length is None else max_length,
            repetition_penalty=(self.repetition_penalty if repetition_penalty is None
                                else repetition_penalty),
        )

    # ---- the whole thing -----------------------------------------------------------

    def __call__(self, image: Union[str, os.PathLike, Image.Image], *,
                 segments_dir: Optional[str] = None, return_segments: bool = False, **kwargs):
        """Transcribe one page and return its ABC.

        ``return_segments=True`` also returns the per-system ABC and the segment paths, which
        is what the evaluation code wants.
        """
        tmp = None
        if isinstance(image, Image.Image):
            tmp = tempfile.TemporaryDirectory()
            path = os.path.join(tmp.name, "page.png")
            image.save(path, format="PNG")
            image = path

        held = None
        if segments_dir is None:
            held = tempfile.TemporaryDirectory()
            segments_dir = held.name
        try:
            seg_kwargs = {k: kwargs.pop(k) for k in ("yolo_conf", "yolo_imgsz") if k in kwargs}
            paths = self.segment(image, segments_dir, **seg_kwargs)
            per_system, merged = self.transcribe(paths, **kwargs)
        finally:
            if held is not None:
                held.cleanup()
            if tmp is not None:
                tmp.cleanup()
        return (merged, per_system, paths) if return_segments else merged

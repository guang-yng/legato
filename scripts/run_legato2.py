#!/usr/bin/env python3
"""Transcribe one page, or one PDF, with Legato 2.

The pipeline lives in legato/pipeline.py; this is the command line around it. Use
scripts/eval_legato2.py for a whole dataset instead.

    python scripts/run_legato2.py --image_path page.png --model_path guangyangmusic/legato-2

A PDF is rendered to a single tall image first, so a multi-page score is read as one piece
and later systems stay conditioned on the ones before them.
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from legato.pipeline import (  # noqa: E402
    DEFAULT_BEAM_SIZE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_PDF_DPI,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_IMGSZ,
    Legato2,
    render_pdf_as_vertical_image,
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image_path", required=True, help="Image or PDF to transcribe")
    p.add_argument("--model_path", required=True,
                   help="Model directory or Hugging Face repository, e.g. guangyangmusic/legato-2")
    p.add_argument("--processor_path", default=None, help="Defaults to --model_path")
    p.add_argument("--segmenter", default=None,
                   help="YOLO weights; defaults to segmenter.pt inside --model_path")
    p.add_argument("--segments_dir", default="./segments",
                   help="Where the per-system crops are written")
    p.add_argument("--yolo_conf", type=float, default=DEFAULT_YOLO_CONF)
    p.add_argument("--yolo_imgsz", type=int, default=DEFAULT_YOLO_IMGSZ)
    p.add_argument("--pdf_dpi", type=int, default=DEFAULT_PDF_DPI,
                   help="Resolution used when a PDF is rendered to an image")
    p.add_argument("--beam_size", type=int, default=DEFAULT_BEAM_SIZE,
                   help="Beam size for generation (default: greedy)")
    p.add_argument("--repetition_penalty", type=float, default=DEFAULT_REPETITION_PENALTY)
    p.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", default=None, help="Write the ABC here instead of stdout")
    p.add_argument("--segments_output", default=None,
                   help="Write the per-system ABC here as JSON")
    args = p.parse_args()

    image_path = args.image_path
    if image_path.lower().endswith(".pdf"):
        image_path = render_pdf_as_vertical_image(
            image_path, str(Path(args.segments_dir) / "rendered_pdfs"), args.pdf_dpi)

    omr = Legato2.from_pretrained(
        args.model_path, segmenter=args.segmenter, processor_path=args.processor_path,
        device=args.device, fp16=args.fp16,
        yolo_conf=args.yolo_conf, yolo_imgsz=args.yolo_imgsz, beam_size=args.beam_size,
        repetition_penalty=args.repetition_penalty, max_length=args.max_length)

    abc, per_system, paths = omr(image_path, segments_dir=args.segments_dir,
                                 return_segments=True)
    if args.segments_output:
        import json
        Path(args.segments_output).write_text(
            json.dumps({"segments": per_system, "segment_paths": paths}, ensure_ascii=False),
            encoding="utf-8")
    if args.output:
        Path(args.output).write_text(abc, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(abc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

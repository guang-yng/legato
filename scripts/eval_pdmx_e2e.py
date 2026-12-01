#!/usr/bin/env python3
"""
Legato 2 end to end on the PDMX-Synth test split, starting from the ORIGINAL page PNGs.

Why not the packaged images:
  * PDMX-v1.2-Synth[test].image_paths are pre-cut system crops -- using them would hand
    the model an oracle segmentation.
  * PDMX-v1.1-Synth-whole-page.image is a heavily downscaled rendering built for Legato 1
    (e.g. a 2977x4208 page stored as 342x2871). YOLO cannot segment those: on that packaging
    it found 1 system on a page that actually has 16.

So each piece is reassembled from the original pages under --png_dir, which are recovered
from the segment filenames. A piece may span several pages (51 of the 411 do, up to 17),
and the systems of all its pages are concatenated in reading order, so that
transcribe_segments conditions each system on what the model predicted for the previous
ones -- across page boundaries too.

Usage:
    python scripts/eval_pdmx_e2e.py \\
        --png_dir /path/to/PDMX_v1/png_files \\
        --model_path guangyangmusic/legato-2 \\
        --page_width 0 \\
        --num_gpus 4 \\
        --work_dir pdmx_work \\
        --output_path datasets/PDMX-test_legato2_abc.json
"""
import argparse
import json
import os
import sys

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
from datasets import load_from_disk  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from legato.pipeline import (  # noqa: E402
    DEFAULT_BEAM_SIZE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_SEGMENTER,
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_IMGSZ,
    load_legato,
    process_image_single,
    transcribe_segments,
)

# The other evaluation sets (IMSLP, String Quartets, Lieder) store pages about 1024 px wide,
# which is the scale the YOLO line detector is used at. PDMX's original scans are mixed:
# roughly half are ~1000 px wide, the rest are full 300 dpi pages around 2977x4208. On the
# latter, running YOLO directly finds a single box covering the whole page (20% system
# recall), so pages wider than this are downscaled first. The published run passes 0, which
# keeps the resolution the renderer produced, matching how training segmented its pages.
PAGE_WIDTH = 1024


def resolve_segmenter(args):
    """Same convention as Legato2.from_pretrained: segmenter.pt beside the model."""
    if args.segmenter:
        return args.segmenter
    root = args.model_path
    if not os.path.isdir(root):
        from huggingface_hub import snapshot_download
        root = snapshot_download(root)
    path = os.path.join(root, DEFAULT_SEGMENTER)
    if not os.path.exists(path):
        raise SystemExit(
            f"No segmentation weights at {path}. Pass --segmenter with the YOLO checkpoint, "
            f"or use a model repository that ships {DEFAULT_SEGMENTER}."
        )
    return path


def pages_of(image_paths, png_dir):
    """Recover the original page files, in reading order, from the segment filenames."""
    seen, out = set(), []
    for p in image_paths:
        base = os.path.basename(p)
        page = base.split("__")[-1].split(".png_segment")[0] + ".png"
        if page not in seen:
            seen.add(page)
            out.append(os.path.join(png_dir, page))
    return out


def normalize_page(src, dst, page_width=PAGE_WIDTH):
    """Flatten transparency onto white, then downscale to page_width if it is positive.

    PDMX's page scans are mixed: the ~1000 px wide ones are mode "L", but the full
    300 dpi pages are RGBA. A plain .convert("RGB") turns their transparent background
    black, producing an all-black page on which YOLO detects nothing -- that is what
    dropped system recall to 20% on exactly those pages.
    """
    img = Image.open(src)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[-1])
        img = canvas
    else:
        img = img.convert("RGB")
    if page_width > 0 and img.width > page_width:
        img = img.resize((page_width, round(img.height * page_width / img.width)), Image.LANCZOS)
    img.save(dst, format="PNG", compress_level=1)
    return dst


def process_shard(args_tuple):
    gpu_id, indices, args = args_tuple
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    ds = load_from_disk(args.dataset_path)[args.split]
    yolo = YOLO(resolve_segmenter(args))
    model, processor = load_legato(args.model_path, args.processor_path, device, args.fp16)

    segments_dir = os.path.join(args.work_dir, "segments")
    results_dir = args.results_dir or os.path.join(args.work_dir, "results")
    pages_dir = os.path.join(args.work_dir, "pages")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(pages_dir, exist_ok=True)

    results = []
    for idx in tqdm(indices, desc=f"GPU {gpu_id}", position=gpu_id):
        # Per-piece results make the run resumable after preemption
        rp = os.path.join(results_dir, f"{idx}.json")
        if os.path.exists(rp):
            with open(rp) as f:
                results.append(tuple(json.load(f)))
            continue

        seg_paths = []
        for pno, page in enumerate(pages_of(ds[idx]["image_paths"], args.png_dir)):
            if not os.path.exists(page):
                print(f"[{idx}] missing page {page}", file=sys.stderr)
                continue
            page = normalize_page(page, os.path.join(pages_dir, f"{idx}_p{pno}.png"), args.page_width)
            out = yolo(page, conf=args.yolo_conf, imgsz=args.yolo_imgsz,
                       device=device, verbose=False)[0]
            bboxes = out.boxes.xyxy.cpu().tolist()
            _, paths, warn = process_image_single(
                page, f"{idx}_p{pno}", bboxes,
                out_root=segments_dir, shard_rel="",
                png_compress=1, png_optimize=False,
            )
            if warn:
                print(f"[{idx} page {pno}] {warn}", file=sys.stderr)
            seg_paths.extend(paths)

        if not seg_paths:
            print(f"[{idx}] WARNING: no systems found on any page", file=sys.stderr)
            seg_paths = pages_of(ds[idx]["image_paths"], args.png_dir)[:1]

        segs, merged = transcribe_segments(
            seg_paths, model, processor, device=device,
            beam_size=args.beam_size, max_length=args.max_length,
            repetition_penalty=args.repetition_penalty,
        )
        result = (idx, segs, merged, seg_paths)
        with open(rp + ".tmp", "w") as f:
            json.dump(result, f)
        os.replace(rp + ".tmp", rp)
        results.append(result)
    return results


def main():
    ap = argparse.ArgumentParser(description="End-to-end Legato 2 inference over PDMX-Synth test pages.")
    ap.add_argument("--dataset_path", default=str(REPO_ROOT / "datasets/PDMX-v1.2-Synth"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--png_dir", default=os.environ.get("PDMX_PNG_DIR"),
                    help="PDMX's original page renderings (PDMX_v1/png_files); "
                         "defaults to $PDMX_PNG_DIR")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--processor_path", default=None)
    ap.add_argument("--segmenter", default=None,
                    help=f"YOLO weights for line segmentation; "
                         f"defaults to {DEFAULT_SEGMENTER} inside --model_path")
    ap.add_argument("--page_width", type=int, default=PAGE_WIDTH,
                    help="downscale pages to this width; 0 keeps the native resolution the renderer produced")
    ap.add_argument("--yolo_conf", type=float, default=DEFAULT_YOLO_CONF)
    ap.add_argument("--yolo_imgsz", type=int, default=DEFAULT_YOLO_IMGSZ)
    ap.add_argument("--beam_size", type=int, default=DEFAULT_BEAM_SIZE)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--num_gpus", type=int, default=1)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--results_dir", default=None,
                    help="Where per-piece results are kept for resuming (default: <work_dir>/results)")
    ap.add_argument("--output_path", required=True)
    args = ap.parse_args()
    if not args.png_dir:
        raise SystemExit("Pass --png_dir with PDMX's png_files directory, or set PDMX_PNG_DIR.")
    if args.processor_path is None:
        args.processor_path = args.model_path
    args.work_dir = os.path.abspath(args.work_dir)

    n = len(load_from_disk(args.dataset_path)[args.split])
    num_gpus = min(args.num_gpus, torch.cuda.device_count(), n)
    print(f"{n} pieces, {num_gpus} GPUs, beam_size={args.beam_size}, repetition_penalty={args.repetition_penalty}, "
          f"pages from {args.png_dir}, work_dir={args.work_dir}", flush=True)

    shards = [(g, list(range(g, n, num_gpus)), args) for g in range(num_gpus)]
    mp.set_start_method("spawn", force=True)
    with mp.Pool(processes=num_gpus) as pool:
        shard_results = pool.map(process_shard, shards)

    results = sorted((r for s in shard_results for r in s), key=lambda r: r[0])
    assert [r[0] for r in results] == list(range(n))

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump({
            "abc_transcription": [r[2] for r in results],
            "segments_transcription": [r[1] for r in results],
            "segment_paths": [r[3] for r in results],
        }, f)
    tot = sum(len(r[3]) for r in results)
    print(f"Done -> {args.output_path} ({tot} systems from YOLO)", flush=True)


if __name__ == "__main__":
    main()

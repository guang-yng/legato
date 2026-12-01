#!/usr/bin/env python3
"""
End-to-end Legato2 inference over a page-level dataset: YOLO line segmentation
followed by line-by-line Legato transcription and ABC merging, for every page.

Output is a `*_abc.json` file consumable by scripts/eval_pipeline_OMR-NED.py.
Decoding is fixed to the paper setting: greedy search with repetition penalty 1.1.

--dataset_path is either a dataset saved with `save_to_disk` or a Hugging Face
Hub dataset id (its `train` split is used).

Usage:
    python scripts/eval_legato2.py \
        --dataset_path guangyangmusic/IMSLP-Piano-Scores \
        --model_path guangyangmusic/legato-2 \
        --output_path datasets/CameraIMSLP_legato2_abc.json \
        --num_gpus 2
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
from datasets import load_dataset, load_from_disk  # noqa: E402
from tqdm import tqdm  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from legato.pipeline import load_legato, process_image_single, transcribe_segments  # noqa: E402



def resolve_segmenter(args):
    """Same convention as Legato2.from_pretrained: segmenter.pt beside the model."""
    if args.segmenter:
        return args.segmenter
    root = args.model_path
    if not os.path.isdir(root):
        from huggingface_hub import snapshot_download
        root = snapshot_download(root)
    path = os.path.join(root, "segmenter.pt")
    if not os.path.exists(path):
        raise SystemExit(
            f"No segmentation weights at {path}. Pass --segmenter with the YOLO checkpoint, "
            f"or use a model repository that ships segmenter.pt."
        )
    return path


def load_pages(dataset_path):
    if os.path.isdir(dataset_path):
        return load_from_disk(dataset_path)
    return load_dataset(dataset_path, split="train")


def resolve_image_column(dataset, image_column):
    if image_column is not None:
        return image_column
    for col in ["image_imslp", "image"]:
        if col in dataset.column_names:
            return col
    raise ValueError(f"No image column found in {dataset.column_names}; pass --image_column")


def process_shard(args_tuple):
    gpu_id, indices, args = args_tuple
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    dataset = load_pages(args.dataset_path)
    image_column = resolve_image_column(dataset, args.image_column)
    yolo = YOLO(resolve_segmenter(args))
    model, processor = load_legato(args.model_path, args.processor_path, device, args.fp16)

    pages_dir = os.path.join(args.work_dir, "pages")
    segments_dir = os.path.join(args.work_dir, "segments")
    results_dir = args.results_dir or os.path.join(args.work_dir, "results")
    os.makedirs(pages_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    results = []
    for idx in tqdm(indices, desc=f"GPU {gpu_id}", position=gpu_id):
        # Per-page results make the run resumable after preemption
        result_path = os.path.join(results_dir, f"{idx}.json")
        if os.path.exists(result_path):
            with open(result_path) as f:
                results.append(tuple(json.load(f)))
            continue

        page_path = os.path.join(pages_dir, f"{idx}.png")
        dataset[idx][image_column].convert("RGB").save(page_path, format="PNG", compress_level=1)

        yolo_out = yolo(page_path, conf=args.yolo_conf, imgsz=args.yolo_imgsz, device=device, verbose=False)[0]
        bboxes = yolo_out.boxes.xyxy.cpu().tolist()
        _, segment_paths, warn = process_image_single(
            page_path, str(idx), bboxes,
            out_root=segments_dir, shard_rel="",
            png_compress=1, png_optimize=False,
        )
        if warn:
            print(f"[page {idx}] {warn}", file=sys.stderr)
        if not segment_paths:
            print(f"[page {idx}] WARNING: YOLO found no systems; transcribing the whole page as one segment", file=sys.stderr)
            segment_paths = [page_path]

        segments_pred, merged_pred = transcribe_segments(
            segment_paths, model, processor, device=device,
            beam_size=args.beam_size, max_length=args.max_length,
            repetition_penalty=args.repetition_penalty,
        )
        result = (idx, segments_pred, merged_pred, segment_paths)
        with open(result_path + ".tmp", "w") as f:
            json.dump(result, f)
        os.replace(result_path + ".tmp", result_path)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description="End-to-end YOLO + Legato2 inference over a page-level dataset.")
    parser.add_argument("--dataset_path", required=True, help="HF dataset on disk with page images")
    parser.add_argument("--image_column", default=None, help="Image column (default: image_imslp if present, else image)")
    parser.add_argument("--model_path", required=True, help="Legato2 model path or HF ID")
    parser.add_argument("--processor_path", default=None, help="Processor path (defaults to model_path)")
    parser.add_argument(
        "--segmenter",
        default=None,
        help="YOLO weights for line segmentation; defaults to segmenter.pt inside --model_path",
    )
    parser.add_argument("--yolo_conf", type=float, default=0.7)
    parser.add_argument("--yolo_imgsz", type=int, default=640)
    parser.add_argument("--beam_size", type=int, default=1, help="Beam size for generation (default: greedy)")
    parser.add_argument("--repetition_penalty", type=float, default=1.1, help="Repetition penalty for generation")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--work_dir", default=None, help="Where page images and segments are written (default: <output>_work)")
    parser.add_argument("--results_dir", default=None,
                        help="Where per-page results are kept for resuming (default: <work_dir>/results); "
                             "lets the bulky pages and segments live on node-local storage")
    parser.add_argument("--output_path", required=True, help="Output JSON; should end with _abc.json for the OMR-NED pipeline")
    parser.add_argument("--gt_json", default=None, help="Also write the dataset's musicxml column here, for use as --ground_truth")
    args = parser.parse_args()

    if args.processor_path is None:
        args.processor_path = args.model_path
    if args.work_dir is None:
        args.work_dir = args.output_path.replace(".json", "") + "_work"
    args.work_dir = os.path.abspath(args.work_dir)

    dataset = load_pages(args.dataset_path)
    num_pages = len(dataset)
    if args.gt_json:
        with open(args.gt_json, "w") as f:
            json.dump(list(dataset["musicxml"]), f)
    num_gpus = min(args.num_gpus, torch.cuda.device_count(), num_pages)
    print(f"{num_pages} pages, {num_gpus} GPUs, beam_size={args.beam_size}, "
          f"repetition_penalty={args.repetition_penalty}, work_dir={args.work_dir}")

    # Round-robin so that long pieces are spread across GPUs
    shards = [(g, list(range(g, num_pages, num_gpus)), args) for g in range(num_gpus)]
    mp.set_start_method("spawn", force=True)
    with mp.Pool(processes=num_gpus) as pool:
        shard_results = pool.map(process_shard, shards)

    results = sorted((r for shard in shard_results for r in shard), key=lambda r: r[0])
    assert [r[0] for r in results] == list(range(num_pages))

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump({
            "abc_transcription": [r[2] for r in results],
            "segments_transcription": [r[1] for r in results],
            "segment_paths": [r[3] for r in results],
        }, f)
    print("Inference completed. Output saved to:", args.output_path)


if __name__ == "__main__":
    main()

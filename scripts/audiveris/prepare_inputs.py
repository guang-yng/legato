#!/usr/bin/env python3
"""Write the page images Audiveris reads for one benchmark into <work>/in_<tag>/.

Benchmark pages are the dataset's image column, one page per row, named by row index
(0000.png, ...). PDMX-Synth test pages are the renderer's full pages, named after the page
(4863386_page001.png, ...), because one piece can span several pages.

Every page is then rescaled from an assumed 72 DPI toward 300 DPI with PIL's bicubic filter,
capped at 20,000,000 pixels (Audiveris rejects larger sheets), truncating the new size.
"""
import argparse
import os

from datasets import load_from_disk
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SOURCE_DPI, TARGET_DPI, MAX_PIXELS = 72.0, 300.0, 20_000_000
BENCHMARKS = {
    "imslp": ("datasets/CameraIMSLP", "image"),
    "liedercam": ("datasets/OpenScore-Lieder", "image_imslp"),
    "liederren": ("datasets/OpenScore-Lieder", "image_mscore"),
    "sqcam": ("datasets/OpenScore-StringQuartets", "image_imslp"),
    "sqren": ("datasets/OpenScore-StringQuartets", "image_mscore"),
}


def pdmx_pages(image_paths):
    """Page names of a PDMX piece, in reading order, from its system-crop paths."""
    seen, out = set(), []
    for p in image_paths:
        page = os.path.basename(p).split("__")[-1].split(".png_segment")[0]
        if page not in seen:
            seen.add(page)
            out.append(page)
    return out


def normalize(img, dst):
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[-1])
        img = canvas
    elif img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    scale = TARGET_DPI / SOURCE_DPI
    if w * h * scale * scale > MAX_PIXELS:
        scale = (MAX_PIXELS / (w * h)) ** 0.5
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    dpi = round(scale * SOURCE_DPI)
    img.resize((nw, nh), Image.BICUBIC).save(dst, format="PNG", dpi=(dpi, dpi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", choices=[*BENCHMARKS, "pdmx"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--pdmx_dataset", default="datasets/PDMX-v1.2-Synth")
    ap.add_argument("--pdmx_pages", default=os.environ.get("PDMX_PNG_DIR"),
                    help="PDMX's png_files directory (default: $PDMX_PNG_DIR)")
    args = ap.parse_args()

    out = os.path.join(args.work, f"in_{args.tag}")
    os.makedirs(out, exist_ok=True)
    if args.tag == "pdmx":
        if not args.pdmx_pages:
            ap.error("pass --pdmx_pages with PDMX's png_files directory, or set PDMX_PNG_DIR")
        ds = load_from_disk(os.path.join(args.repo, args.pdmx_dataset))["test"]
        pages = dict.fromkeys(pg for row in ds["image_paths"] for pg in pdmx_pages(row))
        for pg in pages:
            normalize(Image.open(os.path.join(args.pdmx_pages, f"{pg}.png")), os.path.join(out, f"{pg}.png"))
        n = len(pages)
    else:
        path, col = BENCHMARKS[args.tag]
        ds = load_from_disk(os.path.join(args.repo, path))
        for i, img in enumerate(ds[col]):
            normalize(img, os.path.join(out, f"{i:04d}.png"))
        n = len(ds)
    print(f"{args.tag}: wrote {n} pages to {out}")


if __name__ == "__main__":
    main()

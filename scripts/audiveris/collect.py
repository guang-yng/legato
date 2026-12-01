#!/usr/bin/env python3
"""Turn <work>/out_<tag>/*.mxl into a prediction JSON: one MusicXML string per dataset item.

A page split into movements (<page>.mvt1.mxl, <page>.mvt2.mxl, ...) is merged part-wise in
movement order, and so are the pages of a multi-page PDMX piece. Pages without an export
become an empty string, which musicdiff scores as a total miss.
"""
import argparse
import json
import os
import re
import sys
import zipfile
from xml.etree import ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_inputs import BENCHMARKS, pdmx_pages  # noqa: E402
from datasets import load_from_disk  # noqa: E402


def read_mxl(path):
    """Return the MusicXML text inside an .mxl container."""
    with zipfile.ZipFile(path) as z:
        target = None
        if "META-INF/container.xml" in z.namelist():
            el = ET.fromstring(z.read("META-INF/container.xml")).find(".//{*}rootfile")
            if el is not None:
                target = el.get("full-path")
        if target is None or target not in z.namelist():
            cands = [n for n in z.namelist() if n.endswith(".xml") and not n.startswith("META-INF")]
            if not cands:
                raise ValueError("no score entry")
            target = cands[0]
        return z.read(target).decode("utf-8", errors="replace")


def merge_scores(xmls):
    """Concatenate several score-partwise documents by appending their parts' measures."""
    if len(xmls) == 1:
        return xmls[0]
    base = ET.fromstring(xmls[0])
    base_parts = {p.get("id"): p for p in base.findall("part")}
    for extra in xmls[1:]:
        try:
            tree = ET.fromstring(extra)
        except ET.ParseError:
            continue
        for part in tree.findall("part"):
            tgt = base_parts.get(part.get("id"))
            if tgt is None:
                base.append(part)
                base_parts[part.get("id")] = part
            else:
                for measure in part.findall("measure"):
                    tgt.append(measure)
    return ET.tostring(base, encoding="unicode")


def exports(out_dir):
    """Page name -> its .mxl paths in movement order."""
    pages = {}
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".mxl"):
            m = re.match(r"^(.*)\.mvt(\d+)$", f[:-4])
            page, mvt = (m.group(1), int(m.group(2))) if m else (f[:-4], 0)
            pages.setdefault(page, []).append((mvt, os.path.join(out_dir, f)))
    return {k: [p for _, p in sorted(v)] for k, v in pages.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", choices=[*BENCHMARKS, "pdmx"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ap.add_argument("--pdmx_dataset", default="datasets/PDMX-v1.2-Synth")
    args = ap.parse_args()

    pages = exports(os.path.join(args.work, f"out_{args.tag}"))
    if args.tag == "pdmx":
        ds = load_from_disk(os.path.join(args.repo, args.pdmx_dataset))["test"]
        items = [pdmx_pages(row) for row in ds["image_paths"]]
    else:
        path, _ = BENCHMARKS[args.tag]
        items = [[f"{i:04d}"] for i in range(len(load_from_disk(os.path.join(args.repo, path))))]

    out = []
    for item in items:
        xmls = [read_mxl(p) for page in item for p in pages.get(page, [])]
        out.append(merge_scores(xmls) if xmls else "")
    json.dump(out, open(args.output, "w"))
    print(f"{args.tag}: {len(out)} items, {sum(1 for x in out if not x)} without output -> {args.output}")


if __name__ == "__main__":
    main()

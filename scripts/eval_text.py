"""Text-recognition evaluation on OpenScore String Quartets (the paper's text table).

Every page's text is split into title (ABC `T:`), composer (`C:`) and "others": the quoted
ABC annotations, leaving out `w:` lyric lines and `="..."` voice names, with the `_`/`^`
placement prefixes removed. Voice names are extracted but not scored.

* CER per field: Levenshtein distance summed over pages / ground-truth characters x 100.
  `total` scores the fields joined as `title__composer__others`.
* Unordered CER: set edit distance (edist) between the `__`-separated items, with
  Levenshtein distance as the item cost, normalized by the ground-truth character count.
  This is the only score for PaddleOCR, whose output has no field structure.

The ground truth (`--gt`) comes from scripts/text_gt/build_text_gt.py: the dataset MusicXML
converted with xml2abc v174, with titles, composer and part names corrected to match the
printed page.

Every page counts: a missing or failed prediction is an empty string. MusicXML predictions
(Audiveris) are converted with utils/xml2abc.py (xml2abc v167) first.

Usage:
    python scripts/eval_text.py --gt datasets/OpenScore-StringQuartets_text-gt.json \
        --pred "Audiveris=audiverisocr_sqrenbc_xml.json" --pred "Legato 2=prediction_abc.json" \
        --paddleocr "PaddleOCR=paddleocr_dir_pipeline/output"
"""
import json
import os
import subprocess
import sys
import tempfile
from argparse import ArgumentParser

import regex
from edist import seted
from Levenshtein import distance

XML2ABC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils", "xml2abc.py")


def l_distance(a, b):
    return distance(a if a is not None else "", b if b is not None else "")


def extract_text(abc_content):
    """(title, composer, voices, others) of one ABC page."""
    title, composer = "", ""
    for line in abc_content.splitlines():
        if line.startswith("T:"):
            title = line[2:].strip()
        elif line.startswith("C:"):
            composer = line[2:].strip()
    nms = "__".join(regex.findall(r' nm="([^"]*)"', abc_content))
    snms = "__".join(regex.findall(r'snm="([^"]*)"', abc_content))
    voices = f"{nms}__{snms}"
    body = "\n".join(line for line in abc_content.splitlines() if not line.startswith("w:"))
    matches = regex.findall(r'="[^"]*"(*SKIP)(*FAIL)|"([^"]*)"', body)
    others = "__".join(m.removeprefix("_").removeprefix("^") for m in matches)
    return title, composer, voices, others


def revert_to_list(text):
    return text.split("__")


def page_id(path):
    return os.path.splitext(os.path.basename(path))[0].split("__")[-1].replace("_", " ")


def xml_to_abc(xml):
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False) as f:
        f.write(xml)
    try:
        return subprocess.run([sys.executable, XML2ABC, f.name], capture_output=True, text=True).stdout
    finally:
        os.unlink(f.name)


def load_predictions(path):
    data = json.load(open(path))
    if isinstance(data, dict):
        data = data.get("abc_transcription") or data.get("xml_transcription")
    out = []
    for x in data:
        x = x or ""
        out.append(xml_to_abc(x) if x.lstrip().startswith("<") else x)
    return out


def load_paddleocr(directory, filenames):
    """PaddleOCR page JSONs matched to the ground-truth pages by file name."""
    texts = {}
    for root, _, files in os.walk(directory, followlinks=True):
        for f in files:
            if f.endswith(".json"):
                data = json.load(open(os.path.join(root, f)))
                if "pages" in data:
                    blocks = [r["block_content"] for p in data["pages"] for r in p["parsing_res_list"]]
                    texts.setdefault(page_id(f), "__".join(blocks))
    return [texts.get(page_id(f)) for f in filenames]


def unordered_cer(preds, refs):
    num = sum(seted.seted(revert_to_list(r), revert_to_list(p), delta=l_distance) for p, r in zip(preds, refs))
    return num / sum(len(t) for r in refs for t in revert_to_list(r)) * 100


def scores(pred_abc, gt):
    pred = [extract_text(a) for a in pred_abc]
    cer = lambda k: sum(distance(p[k], g[k]) for p, g in zip(pred, gt)) / sum(len(g[k]) for g in gt) * 100
    joined = lambda t: f"{t[0]}__{t[1]}__{t[3]}"
    p_all, g_all = [joined(p) for p in pred], [joined(g) for g in gt]
    return {"title": cer(0), "composer": cer(1), "others": cer(3),
            "total": sum(distance(p, g) for p, g in zip(p_all, g_all)) / sum(map(len, g_all)) * 100,
            "unordered": unordered_cer(p_all, g_all), "empty": sum(1 for a in pred_abc if not a.strip())}


def main():
    parser = ArgumentParser()
    parser.add_argument("--gt", required=True, help="JSON with parallel `filename` and `abc` lists")
    parser.add_argument("--pred", action="append", default=[], help="NAME=prediction JSON (ABC or MusicXML)")
    parser.add_argument("--paddleocr", action="append", default=[], help="NAME=PaddleOCR output directory")
    parser.add_argument("--output", help="write the scores here as JSON")
    args = parser.parse_args()

    gt_data = json.load(open(args.gt))
    gt = [extract_text(a) for a in gt_data["abc"]]
    gt_joined = [f"{g[0]}__{g[1]}__{g[3]}" for g in gt]

    results = {}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        preds = load_predictions(path)
        assert len(preds) == len(gt), f"{name}: {len(preds)} predictions for {len(gt)} pages"
        results[name] = scores(preds, gt)
    for spec in args.paddleocr:
        name, path = spec.split("=", 1)
        texts = load_paddleocr(path, gt_data["filename"])
        results[name] = {"unordered": unordered_cer([t or "" for t in texts], gt_joined),
                         "empty": sum(1 for t in texts if t is None)}

    print(f"{'':12s} {'title':>7s} {'composer':>9s} {'others':>7s} {'total':>7s} {'unordered':>9s} {'empty':>6s}")
    for name, r in results.items():
        cells = [f"{r[k]:7.2f}" if k in r else f"{'-':>7s}" for k in ("title", "composer", "others", "total")]
        print(f"{name:12s} {cells[0]} {cells[1]:>9s} {cells[2]} {cells[3]} {r['unordered']:9.2f} {r['empty']:6d}")
    if args.output:
        json.dump(results, open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()

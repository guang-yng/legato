"""Build the text ground truth for the String Quartets text-recognition table.

Each page's MusicXML is converted with xml2abc v174 (vendored next to this file; the repo's
software/xml2abc.py is v167 and writes grace notes differently). The text is then fixed to
match what is printed on the page:

* title: the full work title on page 1, the running header on every other page;
* composer (`C:`): only on page 1;
* part names (`nm=`/`snm=`): only on pages where a movement starts.

The titles below were typed from the printed pages. This is the script that produced the
`abc` column used as ground truth in the paper; rerunning it on dataset revision
7a11fe07f9aeb504d3e2331e4018f2dcae01150d reproduces all 252 pages exactly.

Usage:
    python scripts/text_gt/build_text_gt.py --output datasets/OpenScore-StringQuartets_text-gt.json
"""
import json
import os
import re
import subprocess
import sys
from argparse import ArgumentParser

from datasets import load_dataset

DATASET = "guangyangmusic/OpenScore-StringQuartets"
REVISION = "7a11fe07f9aeb504d3e2331e4018f2dcae01150d"
XML2ABC_CMD = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "xml2abc_v174.py"),
               "-m", "0", "-d", "8", "-x", "-i"]

# Running header printed on pages other than the first.
FILENAME_TO_ABBR_TITLE = {
    'IMSLP04755_Beethoven_Op18No1': 'L.v. Beethoven - Op.18 No.1 -',
    'IMSLP04047_Schubert_DeathAndTheMaiden': 'F. Schubert - D.810, No.14 ("Death and the Maiden")',
    'IMSLP17231_Elgar_Op83': 'E. Elgar - Op.83',
    'IMSLP04771_Beethoven_GrosseFuge': 'L.v. Beethoven - Op.133',
    'IMSLP28078_Haydn_Op76No2': 'J. Haydn - Hob.III:76, Op.76 No.2',
    'IMSLP407265_Dvorak_Op51': 'A. Dvořák - Op.51',
    'IMSLP79337_RichardStrauss_Op2': 'R. Strauss - Op.2',
}

# Pages where a movement starts; page 1 also carries the full work title.
FILENAME_TO_MOVEMENT_TITLE = {
    'IMSLP04755_Beethoven_Op18No1': {
        1: 'String Quartet No.1\nT:Op.18 No.1', 8: '', 13: '', 15: ''
    },
    'IMSLP04047_Schubert_DeathAndTheMaiden': {
        1: 'String Quartet in D minor\nT:D.810, No.14 ("Death and the Maiden")', 13: '', 19: '', 22: '',
    },
    'IMSLP17231_Elgar_Op83': {
        1: 'String Quartet\nT:Op.83', 18: '', 34: ''
    },
    'IMSLP04771_Beethoven_GrosseFuge': {
        1: 'Grosse Fuge in B-flat major\nT:Op.133',
    },
    'IMSLP28078_Haydn_Op76No2': {
        1: 'String Quartet in D minor - "Quinten"\nT:Hob.III:76, Op.76 No.2', 10: '', 16: '', 19: ''
    },
    'IMSLP407265_Dvorak_Op51': {
        1: 'String Quartet No.10\nT:Op.51', 14: '', 25: '', 30: ''
    },
    'IMSLP79337_RichardStrauss_Op2': {
        1: 'String Quartet in A minor\nT:Op.2', 15: '', 20: '', 26: ''
    },
}


def correct_abc(abc, piece, page_num):
    if page_num == 1:
        title = FILENAME_TO_MOVEMENT_TITLE[piece][page_num]
    else:
        title = FILENAME_TO_ABBR_TITLE[piece]
    abc = re.sub(r"T:.*\n", f"T:{title}\n", abc)
    if page_num != 1:
        abc = re.sub(r"C:.*\n", "", abc)
    if page_num not in FILENAME_TO_MOVEMENT_TITLE[piece]:
        abc = re.sub(r"s?nm=\"[^\"]*\"", "", abc)
    return abc


def page_to_abc(filename, musicxml):
    result = subprocess.run(XML2ABC_CMD, input=musicxml, text=True, capture_output=True, check=True)
    piece, page = filename.split(" ")
    return correct_abc(result.stdout, piece, int(page))


def main():
    parser = ArgumentParser()
    parser.add_argument("--output", required=True, help="JSON with parallel `filename` and `abc` lists")
    args = parser.parse_args()

    ds = load_dataset(DATASET, revision=REVISION, split="train").select_columns(["filename", "musicxml"])
    filenames, abcs = [], []
    for row in ds:
        filenames.append(row["filename"])
        abcs.append(page_to_abc(row["filename"], row["musicxml"]))
    with open(args.output, "w") as f:
        json.dump({"source": f"{DATASET}@{REVISION}, scripts/text_gt/build_text_gt.py",
                   "filename": filenames, "abc": abcs}, f)
    print(f"wrote {len(abcs)} pages to {args.output}")


if __name__ == "__main__":
    main()

# LEGATO 2: Toward Multimodal Sheet Music Recognition and Understanding

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3129/)
[![PyTorch 2.6.0](https://img.shields.io/badge/PyTorch-2.6.0-%23ee4c2c?logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.md)

Official repository for the paper:  
**["LEGATO 2: Toward Multimodal Sheet Music Recognition and Understanding"](https://arxiv.org/abs/2607.05769)** — NeurIPS 2026

> Looking for LEGATO, the model from the ICLR 2026 paper
> ["LEGATO: Large-Scale End-to-End Generalizable Approach to Typeset OMR"](https://arxiv.org/abs/2506.19065)?
> Its code and instructions are at [v1.0](https://github.com/guang-yng/legato/tree/v1.0).

Legato 2 is two models that work together. A detector finds the systems on a page, and a
transcriber reads each one in turn, conditioned on the ABC it has already produced for the
systems above it, so the notation stays consistent down the page. Its text-aware tokenizer
also lets it transcribe the text embedded in the score, such as titles, composer names and
annotations.

Both models are released together in one repository, because a change to either one changes the result:

|Model|Link|
|-|-|
|legato-2|[guang-yang/legato-2](https://huggingface.co/guang-yang/legato-2)|

`model.safetensors` is the transcriber and `segmenter.pt` is the YOLO line detector.

## 🛠️ Setup

We use [uv](https://docs.astral.sh/uv/) to manage the environment:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install pymupdf  # only needed to transcribe PDFs
```

## 🔍 Inference

### Python

Run from the repository root:

```python
from legato.pipeline import Legato2

omr = Legato2.from_pretrained("guang-yang/legato-2", device="cuda:0")
abc = omr("page.png")
abc = omr("page.png", beam_size=10, yolo_conf=0.5)  # override the defaults per call
```

### Command line

```bash
python scripts/run_legato2.py --image_path page.png --model_path guang-yang/legato-2
python scripts/run_legato2.py --image_path score.pdf --model_path guang-yang/legato-2 --output score.abc
```

A PDF is rendered to one tall image first, so a multi-page score is read as a single piece and
later systems stay conditioned on the earlier ones. The per-system crops are written to
`--segments_dir` (default `./segments`); `--segments_output` also saves the ABC of each system
as JSON.

Decoding defaults follow the paper: greedy search (beam size 1), repetition penalty 1.1 and a
maximum length of 2048. Segmentation uses confidence 0.7 at image size 640.

On Apple silicon, run on the CPU (`device="cpu"`, the command-line default on a Mac). With the
pinned torch 2.6, generation on MPS crashes in grouped-query attention, and loading with
`attn_implementation="eager"`, which avoids the crash, was about eight times slower than the CPU
in our test.

## 🎯 Evaluation

### Benchmarks

`scripts/eval_legato2.py` runs segmentation and transcription over every page of a dataset and
writes an `_abc.json` file that the [OMR-NED pipeline](#-omr-ned-evaluation) scores. The
dataset can be a Hugging Face dataset ID or a dataset saved with `save_to_disk`.

```bash
# Camera OpenScore String Quartets
python scripts/eval_legato2.py \
    --dataset_path guang-yang/OpenScore-StringQuartets \
    --model_path guang-yang/legato-2 \
    --output_path outputs/StringQuartets-camera_legato2_abc.json \
    --gt_json outputs/StringQuartets_gt.json \
    --num_gpus 2

PYTHONPATH=. python scripts/eval_pipeline_OMR-NED.py \
    --input_file outputs/StringQuartets-camera_legato2_abc.json \
    --ground_truth outputs/StringQuartets_gt.json
```

`--gt_json` writes the dataset's `musicxml` column to a file that can be passed as
`--ground_truth`. The OpenScore datasets contain both a camera capture (`image_imslp`, the
default) and a rendering (`image_mscore`) of every page; add `--image_column image_mscore` to
evaluate on the rendered pages.

### PDMX-Synth at page level

`scripts/eval_pdmx_e2e.py` evaluates PDMX-Synth at page level. Each piece is reassembled from
the full-page renderings that PDMX-Synth was cut from (`--png_dir`), using the system-level test
split to find each piece's pages (`--dataset_path`), and pages are kept at their native
resolution (`--page_width 0`). Neither input is part of the Hugging Face release yet.

### Results

OMR-NED (lower is better), scored with our [musicdiff fork](https://github.com/guang-yng/efficient-musicdiff)
(5.2) on music21 9.9.1 and converter21 4.0.1, the versions pinned in `requirements.txt`. Predicted ABC is
converted to MusicXML with `utils/abc2xml.py` and rewritten by MuseScore 3.6.2. The MuseScore
step is part of the measurement: skipping it shifts the scores by one to two points.

| Dataset | Legato 2 | LEGATO | Audiveris | Gemini 3.1 Pro |
|---|---:|---:|---:|---:|
| Camera OpenScore String Quartets | **31.6** | 58.3 | 70.6 | 94.8 |
| Rendered OpenScore String Quartets | **17.1** | 32.6 | 37.8 | 93.5 |
| Camera OpenScore Lieder (v1.2) | **38.3** | 49.0 | 52.0 | 87.2 |
| Rendered OpenScore Lieder (v1.2) | **27.7** | 34.4 | 29.5 | 86.7 |
| IMSLP Piano Scores | **36.6** | 43.8 | 66.1 | 89.1 |
| PDMX-Synth test (page level) | **21.7** | 27.4 | 35.3 | 85.2 |

All four systems are scored with the pipeline above. Audiveris is version 5.11.0 with text
recognition enabled (see [`scripts/audiveris`](scripts/audiveris)). These figures differ from the first
arXiv version of the paper because the evaluation was made fully end to end and pinned: PDMX-Synth
pages are segmented by YOLO instead of using stored system crops, IMSLP Piano Scores uses the
PNG images released on Hugging Face, OpenScore Lieder uses version 1.2, and LEGATO is re-run
under the same setup. The next arXiv version will report these numbers.

### Text recognition

`scripts/eval_text.py` computes the character error rates of the paper's text-recognition table
on rendered OpenScore String Quartets. Its reference text is built by
`scripts/text_gt/build_text_gt.py`, which converts each page's MusicXML with xml2abc v174 and
corrects titles, composers and part names to match the printed page.

## 🔥 Training

```bash
bash scripts/train_legato-2.sh
```

This trains the transcriber with `scripts/train_segment_large_tokenizer.py` and
`configs/legato-2.json` using DeepSpeed ZeRO-2. The config expects system-level crops of
PDMX-Synth at `datasets/PDMX-v1.2-Synth`.

## 🔁 MusicXML Conversion & Evaluation

### 🎼 ABC to MusicXML Conversion

Convert ABC predictions to MusicXML using:

```bash
DISPLAY=:0 python utils/convert.py --input_file xxx_abc.json
```

Requirements:
- MuseScore executable at `software/mscore`
- GUI-enabled environment (`DISPLAY=:0`)
- Depends on `utils/abc2xml.py`

### 🎵 OMR-NED Evaluation

Compute Optical Music Recognition Normalized Edit Distance (OMR-NED) using the musicdiff library:

```bash
PYTHONPATH=. python scripts/compute_OMR-NED.py \
    --prediction_file xxx_xml.json \
    --ground_truth path/to/dataset
```

This evaluation:
- Creates temporary folders for predictions and ground truth MusicXML files
- Runs musicdiff evaluation with `--ml_training_evaluation` mode
- Provides detailed error analysis and normalized edit distance metrics
- Saves results to an output folder with comprehensive evaluation reports

Requirements:
- `musicdiff` library installed (`pip install musicdiff`)
- Dataset must contain a `musicxml` column

#### One-step pipeline

`scripts/eval_pipeline_OMR-NED.py` chains ABC-to-MusicXML conversion and OMR-NED scoring, so a raw
ABC prediction file can be evaluated in a single command:

```bash
PYTHONPATH=. python scripts/eval_pipeline_OMR-NED.py \
    --input_file xxx_abc.json \
    --ground_truth path/to/dataset
```

Pass a `xxx_xml.json` file instead to skip the conversion step. The script starts a virtual display
before invoking MuseScore; use `--skip_xvnc` if `DISPLAY` is already set, or point `$XVNC_SCRIPT` at
your own Xvnc launcher.

> ⚠️ `utils/convert.py` and `scripts/compute_OMR-NED.py` infer the file type from the last
> `_`-separated token of the filename, so avoid `.` in the stem (use `v1p1` rather than `v1.1`).


## 📄 Citation

```
@inproceedings{yang2026legato2,
  title={{LEGATO} 2: Toward Multimodal Sheet Music Recognition and Understanding},
  author={Guang Yang and Brian Siyuan Zheng and Victoria Ebert and Noah A. Smith},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  eprint={2607.05769},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2607.05769}
}

@inproceedings{yang2026legato,
  title={{LEGATO}: Large-scale End-to-end Generalizable Approach to Typeset {OMR}},
  author={Guang Yang and Victoria Ebert and Nazif Can Tamer and Brian Siyuan Zheng and Luiza Amador Pozzobon and Noah A. Smith},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  eprint={2506.19065},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2506.19065}
}
```

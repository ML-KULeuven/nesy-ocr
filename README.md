# Neurosymbolic Optical Character Recognition

This is the official repository for the paper *"Neurosymbolic Optical Character Recognition"*. The project combines neural OCR models with
symbolic constraints so predictions can be checked against document structure,
such as arithmetic totals, date ordering, repeated handwritten names, or an
allowed taxon-name vocabulary.

## Repository Structure

```text
├── pyproject.toml                  Python package metadata.
├── README.md                       Project and experiment documentation.
├── src/neurosymbolic_ocr/          Reusable package code.
│   ├── constraints/                Generic constraint interfaces and checks.
│   ├── decoding/                   A* decoding, heuristics, and baselines.
│   ├── evaluation/                 Shared evaluation runners and JSON helpers.
│   ├── models/                     TrOCR and VLM model wrappers.
│   └── node.py                     Search-node representation.
├── experiments/                    Dataset-specific experiments and notebooks.
│   ├── cord_v2/                    Receipt amount extraction and sum constraints.
│   ├── cvl/                        Handwritten-word experiments.
│   ├── docile/                     Invoice date OCR and finetuning.
│   ├── fintabnet/                  Table OCR with arithmetic constraints.
│   └── rmca_taxon_names/           Museum label taxon-name OCR.
├── scripts/                        Small utility scripts.
├── data/                           Local datasets, ignored by git except placeholders.
├── outputs/                        Generated experiment outputs, ignored by git.
├── checkpoints/                    Local model checkpoints, ignored by git.
└── external/                       Cloned external libraries or benchmark code, ignored by git.
```

The reusable package lives under `src/neurosymbolic_ocr/`. Dataset-specific
loaders, constraints, run scripts, and notebooks live under `experiments/`.
Generated files should stay in `data/`, `outputs/`, `checkpoints/`, or another
ignored artifact directory.

## Setup

Use Python 3.10 or newer. From the repository root, install the code as an
editable package:

```bash
pip install -e .
```

`pip install -e .` installs the dependencies from `pyproject.toml` and makes
changes to `src/neurosymbolic_ocr/` and importable experiment modules
immediately available in the active environment.

DocILE experiments also require the official dataset loader:

```bash
pip install --no-deps docile-benchmark
```

The code generally auto-selects CUDA when available, then Apple MPS when
available, and otherwise CPU. Many experiment scripts also have a config field
for setting the device manually.

## Core Package

`src/neurosymbolic_ocr/constraints/` defines generic formula constraints and
consistency-checking helpers. Dataset-specific constraints live in their
experiment folders and are passed into the generic decoding routines.

`src/neurosymbolic_ocr/decoding/` contains the search logic used by the
neurosymbolic OCR experiments. The main path is A* decoding over partial token
sequences, with configurable heuristics and expansion order.

`src/neurosymbolic_ocr/models/` wraps OCR and VLM models. `trocr.py` loads
TrOCR-style `VisionEncoderDecoderModel` checkpoints and exposes OCR helpers for
single images, multiple images, and token-level outputs.

`src/neurosymbolic_ocr/evaluation/` provides common evaluation runners for
neural OCR and neurosymbolic OCR, including utilities for converting model token
outputs to strings and writing JSON records.

## Experiments

Experiment code is grouped by dataset. Most scripts have a config dictionary at
the bottom of the file rather than a complete CLI. Edit that config for full
runs, or import the script functions from notebooks for interactive work.

### CORD v2 Receipt Experiments

Path: `experiments/cord_v2/`

Goal: recognize receipt amounts while enforcing arithmetic consistency between
line-item prices and subtotal fields. These experiments compare plain TrOCR,
neurosymbolic TrOCR, VLM-based OCR, neurosymbolic OCR with VLMs, and
DeepStochLog-style approaches.

Data: download the parquet files from Hugging Face and place them under
`data/cord_v2/`:
https://huggingface.co/datasets/naver-clova-ix/cord-v2

```bash
mkdir -p data/cord_v2

hf download naver-clova-ix/cord-v2 \
  --repo-type dataset \
  --include "*.parquet" \
  --local-dir data/cord_v2

mv data/cord_v2/data/* data/cord_v2/
```

The crop-level inference experiment loads satisfying CORD v2 examples, extracts
amount crops, and enforces a `SUM` constraint over line totals and subtotal.
Start with `experiments/cord_v2/inference/notebooks/visualize_and_test.ipynb`
to inspect the data, crops, constraints, and evaluation behavior interactively.

```bash
python -m experiments.cord_v2.inference.run_inference
```

### CVL Handwriting Experiments

Path: `experiments/cvl/`

Goal: evaluate handwritten word OCR under repeated-name constraints. The
experiment pairs word images from CVL writers and asks neural and neurosymbolic
decoding to recover strings that should match after normalization.

The script evaluates writer pairs, records image-level accuracy, pair-level
accuracy, character error rate, timing, and defaults to neural results. It uses
`microsoft/trocr-large-handwritten` by default and expects CVL data below
`data/cvl/cvl-database-1-1/`.

```bash
python -m experiments.cvl.run_inference
```

### DocILE Single-Date Experiments

Path: `experiments/docile/`

Goal: test constrained OCR on individual business-document date fields. The
single-date workflow crops one annotated date field at a time and constrains
decoding to supported date formats and a valid date range.

Data: DocILE requires access approval from the dataset maintainers. After receiving a
token, clone the official helper repository and download the annotated data:

```bash
git clone https://github.com/rossumai/docile external/docile
DOCILE_TOKEN="paste-token-here"
bash external/docile/download_dataset.sh "$DOCILE_TOKEN" annotated-trainval data/docile --unzip
```

Inspect available local field names:

```bash
python -m experiments.docile.dataset --split val --limit 20
```

Run the single-date inference experiment:

```bash
python -m experiments.docile.inference_single_date.run_inference
```

The finetuning workflow can prerender single-date crops, train a TrOCR model,
and evaluate saved checkpoints.

```bash
python -m experiments.docile.finetuning.prerender_crops
python -m experiments.docile.finetuning.train --seed 0 --k 20 --noise-intensity 0.25
python -m experiments.docile.finetuning.evaluate --noise-intensity 0.0
```

### FinTabNet Table Experiments

Path: `experiments/fintabnet/`

Goal: evaluate OCR over numerical table cells while enforcing arithmetic
relationships from the table structure. These experiments rasterize table PDFs,
crop numerical cells, apply scan/noise augmentations, and compare neural TrOCR
against neurosymbolic decoding with tabular formula constraints.

Data: download FinTabNet from Kaggle:
https://www.kaggle.com/datasets/jiongjiong/fintabnet

The inference script evaluates across DPI levels or noise intensities, records
cell-level and table-level accuracy, and writes JSON summaries under
`outputs/fintabnet/inference/`.

```bash
python -m experiments.fintabnet.inference.run_inference
```

The finetuning folders contain PyTorch Lightning training and evaluation code
for TrOCR models on FinTabNet-derived crops.

### RMCA Taxon-Name Experiments

Path: `experiments/rmca_taxon_names/`

Goal: recognize taxon names from Royal Museum for Central Africa specimen label
images. The symbolic knowledge is a vocabulary of allowed taxon names, loaded
from `data/rmca_taxon_names/taxon_names.json`. Experiments compare raw neural
OCR, nearest-vocabulary post-processing, and neurosymbolic decoding constrained
by the taxon-name set.

> ⚠️ The RMCA taxon-name dataset is not available online yet, and the full
> dataset is too large to upload to OpenReview.

Data: The expected local dataset is specimen-first:

```text
data/rmca_taxon_names/
├── data.yaml
├── taxon_names.json
├── val/<specimen_id>/
│   ├── ground_truth.json
│   ├── <label_image>.jpg
│   └── <label_image>.txt
└── test/<specimen_id>/
    ├── ground_truth.json
    ├── <label_image>.jpg
    └── <label_image>.txt
```

Each text detection file is a YOLO-style annotation with normalized
`x_center y_center width height` values. Class `0` is `tax`.

Run the detector-assisted experiment after training or supplying YOLO weights:

```bash
python -m experiments.rmca_taxon_names.inference_with_text_detection.run_inference
```

Run the crop/no-detector variant:

```bash
python -m experiments.rmca_taxon_names.inference_without_text_detection.run_inference
```

Fine-tune TrOCR on ground-truth taxon-box crops:

```bash
python -m experiments.rmca_taxon_names.finetuning.train
```

Set the arguments in the `config` dictionary under `if __name__ == "__main__":`
in `experiments/rmca_taxon_names/finetuning/train.py`. The default split uses
the first 100 labels of `data/rmca_taxon_names/val/` in sorted annotation-path
order for training and the remaining 61 for validation. Training shuffles only
those 100 labels; `test` remains a separate evaluation partition. Each run
saves its exact annotation paths and specimen IDs in `split.json` alongside
its configuration and metrics.

As in DocILE, the default training mode uses neurosymbolic pseudo-labels and
skips crops when constrained decoding falls back to neural OCR. Validation
uses `label.taxon_name`, the text written on the specimen label. Set
`training_mode` to `"supervised"` to train directly on those annotations instead.
The starting `model_name` is `"microsoft/trocr-base-handwritten"`; it also accepts
a local model directory. `max_length` controls the token limit; annotated
targets that exceed it raise an error rather than being truncated.

Final and best models (selected by case-insensitive validation taxon accuracy
after training updates) are exported in Hugging Face format under
`checkpoints/rmca_taxon_names/finetuning/<run>/`. Run outputs and Lightning
checkpoints go under `outputs/rmca_taxon_names/finetuning/<run>/`.

For evaluation, edit the `config` dictionary at the bottom of
`experiments/rmca_taxon_names/finetuning/evaluate.py`. Set `model_paths` to
one or more exported model folders or Hugging Face IDs, then run:

```bash
python -m experiments.rmca_taxon_names.finetuning.evaluate
```

Evaluation defaults to the held-out 61 `val` labels; set `partition` to
`"test"` to evaluate all test labels. To reproduce a particular training run's
validation selection, set `split_manifest` to that run's `split.json` path.
Evaluation reports exact accuracy, case-insensitive taxon accuracy, and
case-insensitive character error rate (CER), with outputs under
`outputs/rmca_taxon_names/finetuning_evaluation/`. Set `neurosymbolic` to `True`
to also evaluate constrained decoding and report its neural fallback rate.

RMCA-derived data should be handled according to the RMCA data policy and the
project's local license notes. The local dataset currently uses RMCA collection
images and Darwin database taxon metadata for private, educational, and
scientific non-commercial research.

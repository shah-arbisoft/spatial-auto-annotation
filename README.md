# Spatial-Auto-Annotation

[![tests](https://github.com/shah-arbisoft/spatial-auto-annotation/actions/workflows/tests.yml/badge.svg)](https://github.com/shah-arbisoft/spatial-auto-annotation/actions/workflows/tests.yml)

A fully-automatic spatial-relationship annotator for robot-acquired indoor scenes.

Given a raw RGB image, the pipeline detects objects, segments them, estimates
monocular depth, lifts each object to a 3D position, and **computes** the seven
spatial predicates between every ordered pair of objects from geometry — no human
decides any label. It exports scene graphs in the dataset's own formats
(Visual Genome JSON, YOLO txt, h5).

This is the practical artefact of an MSc dissertation (University of Surrey,
MSc Data Science), marked 85%; the MSc was awarded with Distinction. The dissertation validates the labels two ways: **fidelity**
against ~900 human labels (RQ1), and **downstream utility** by training a
controlled relation classifier on human vs. auto labels (RQ2).

> **Key idea.** SGG models like REACT++ *predict* relationships from learned
> visual patterns, and only exist because humans labelled their training data.
> This pipeline *computes* relationships from measured geometry and runs *before*
> any learned relation model. It is the supplier of labelled data, not a
> competitor. This is valid precisely because the seven predicates are spatial
> and therefore computable from geometry. The perception models (detector,
> segmentation, depth) only *measure* where things are; a deterministic rule
> decides the relationship.

## The seven predicates

`behind`, `in front of`, `on`, `under`, `left of`, `right of`, `near`.

Their exact geometric definitions are the graded core of the project and live in
[docs/predicate_spec.md](docs/predicate_spec.md), implemented in
[src/predicates.py](src/predicates.py). The `near` threshold `T` is **fitted to
the human labels**, directly addressing the inconsistency the source paper flagged.

## Pipeline

```
RGB image
  ├─ detect.py    YOLOv10m (trained on the 900) or GroundingDINO  → boxes + classes
  ├─ segment.py   SAM2, box-prompted                              → per-object masks
  ├─ depth.py     Depth Anything v2 Small                         → relative depth map
  ├─ geometry.py  lift mask + depth                               → 3D position per object
  ├─ predicates.py  rules + near-threshold + correction + flags   → 7-predicate triplets
  └─ writers.py   VG JSON / YOLO txt / h5                         → scene graph
```

`pipeline.py` orchestrates these end to end.

## Repository layout

```
configs/      seeds, hyperparameters, thresholds (default.yaml)
data/         empty; the dataset is read in place (see data/README.md)
src/          detect, segment, depth, geometry, predicates, writers, pipeline
eval/         fidelity (RQ1), ablations, classifier + downstream (RQ2)
docs/         predicate_spec.md — the seven-predicate definition
dissertation/ the dissertation sources and its LaTeX build
scripts/      the annotator, the LaTeX build, and helpers
outputs/      tables and figures for the dissertation
```

## Environment

- **Hardware:** developed on one RTX 2060, 6 GB. Depth Anything v2 **Small** and
  a small SAM2 variant are what fit that budget; the benchmark training of
  Chapter 6 was run on Kaggle.
- **Python:** 3.11 or 3.12. Torch and SAM2 ship no wheels for 3.13+, so create
  a 3.11 environment before installing `requirements.txt`. The container
  (`Dockerfile`) pins 3.11 and needs none of this.

```bash
# example, adjust the python launcher to a 3.11/3.12 interpreter
py -3.11 -m venv .venv
.venv\Scripts\activate          # Windows
pip install --upgrade pip
pip install -r requirements.txt # see comments inside for the CUDA build
python scripts/smoke_test.py --image assets/sample.jpg   # confirms depth + SAM2 run
```

## Reproducibility

Everything is seeded (see `configs/default.yaml`) and version-pinned. A Dockerfile
and reproducibility supplement are part of the deliverable. The dataset is CC-BY 4.0.

Reproducing the results end to end:

```bash
python scripts/run_annotator.py          # full dataset (GPU, ~5 min)
python eval/fit_near.py                  # fit + report the near threshold
python eval/fidelity.py                  # RQ1 tables -> outputs/tables/
python scripts/make_audit_pack.py        # manual-audit sample -> outputs/audit/
python scripts/reannotate_from_cache.py  # re-run rules offline after any change
pytest -q                                # rule-layer unit + invariant tests
```

### Data

Clone the released dataset (CC-BY 4.0) and point `dataset.root` in
`configs/default.yaml` at it. The loader expects the release's own layout
(`img_data/group_N/*.jpg` plus the annotation JSONs) and corrects the images'
180-degree EXIF orientation itself; nothing is preprocessed on disk.

### Exact replication in a container

```bash
docker build -t spatial-annotator .          # base image pinned by digest
docker run --rm --gpus all spatial-annotator pytest -q
```

The `Dockerfile` pins Python 3.11, torch 2.5.1+cu121 and SAM2 at commit
`2b90b9f5`, and applies the CUDA-wheel fix described in `requirements.txt`.
Supplementary B of the dissertation records what the built image was checked
against.

### The vision-language arms

Each begins with an API pass that costs money and cannot be repeated
byte-for-byte, so the replies are committed and every scoring step reads them
rather than re-querying. Only step (a) needs a key.

```bash
# (a) label the training images
python scripts/run_vlm_pilot.py --make --n 600 \
    --prompts outputs/vlm_pilot/prompts_train.jsonl
python scripts/run_vlm_pilot.py \
    --replies outputs/vlm_pilot/replies_train_f35.jsonl --model <model>

# (b) the RQ2 fourth arm
python eval/downstream.py --seeds 42,43,44 \
    --vlm-replies outputs/vlm_pilot/replies_train_f35.jsonl \
    --out outputs/rq2_report_vlm.json --table outputs/tables/rq2_vlm.md

# (c) the planner's conditions D and E
python scripts/planner_experiment.py \
    --vlm-replies outputs/vlm_pilot/replies_planner_pro.jsonl
python scripts/run_planner_llm.py --model <model> \
    --replies outputs/planner/replies_pro.jsonl
python eval/score_planner.py --replies outputs/planner/replies_pro.jsonl \
    --out outputs/planner_scores_abcde.json

# (d) the benchmark's third arm
python scripts/export_sgg_benchmark.py \
    --vlm-replies outputs/vlm_pilot/replies_train_f35.jsonl
python eval/seed_stats.py
```

`--vlm-replies` in (b) restricts *every* arm to the pairs the model covered,
not just the new column, which is what makes the four columns comparable.

### The benchmark (Chapter 6)

Runs on Kaggle rather than locally, since REACT++ training needs more than
6 GB. Upload `datasets/spatial_sgg_upload.zip` (built by
`scripts/export_sgg_benchmark.py` and `scripts/export_yolo_det.py`), then
commit the notebooks in `scripts/kaggle/` in order — training in
`notebook_cells.md`, seed replication in `template_seed_replication.ipynb`,
re-evaluation in `template_reeval_group_slices.ipynb` — on a T4 x2 accelerator.
Download each committed version's outputs into `outputs/sgg_benchmark/` and
run `python eval/seed_stats.py`.

### The validation study

Lives in its own public repository (`audit-game`).
`tools/build_validation_set.py` regenerates the claim set and site images
from this repository's caches; `analysis/score_votes.py` scores the exported
votes sheet. The private answer key never enters the public repository.

### What the container was checked against

Build log with per-stage timings: `outputs/docker/build_summary.txt` — base
image 193 s, system packages 31 s, Python dependencies including SAM2 and the
forced CUDA torch reinstall 328 s.

Inside the built image: `pytest -q` reports 66 passed; torch resolves to
`2.5.1+cu121`; sam2, cv2, numpy, scipy, scikit-learn, Pillow and transformers
all import. `/app` is 19.3 MB, most of it the geometry cache. Absent by
design: the dataset, the credentials file (`.env.example` is the only
environment file shipped), rendered annotations, the failure gallery, the
figures and the video frames.

Full verification record, including the file-by-file integrity scan that
catches a half-written image: `outputs/docker/verification.md`.

## Licences

YOLO (Ultralytics) AGPL-3.0 · Depth Anything v2 **Small** Apache 2.0 (avoid
Base/Large — non-commercial) · SAM2 Apache 2.0 · dataset CC-BY 4.0.

## Status

Complete. The pipeline annotates the 836 images with matching frames in about
five minutes on one RTX 2060, and the dissertation reporting it is in
`dissertation/`. The dataset survey behind the protocol is in
[docs/DATASET_NOTES.md](docs/DATASET_NOTES.md): 884 released frames, 838
carrying a non-empty annotation, 9 annotator groups. The loader
([src/dataset.py](src/dataset.py)) and writers ([src/writers.py](src/writers.py))
round-trip the dataset's own annotation format with zero pixel drift.

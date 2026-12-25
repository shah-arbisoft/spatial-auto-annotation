# Reproducing the results

Everything needed to re-run the study. For what the project does and how well it
works, start with the [README](../README.md).

Everything is seeded (see [configs/default.yaml](../configs/default.yaml)) and
version-pinned. The dataset is CC BY 4.0.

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

## The main results, end to end

```bash
python scripts/run_annotator.py          # full dataset (GPU, ~5 min)
python eval/fit_near.py                  # fit + report the near threshold
python eval/fidelity.py                  # RQ1 tables -> outputs/tables/
python scripts/make_audit_pack.py        # manual-audit sample -> outputs/audit/
python scripts/reannotate_from_cache.py  # re-run rules offline after any change
python scripts/make_readme_figures.py    # the README's pictures, from committed results
pytest -q                                # rule-layer unit + invariant tests
```

### Data

Clone the released dataset (CC BY 4.0) and point `dataset.root` in
`configs/default.yaml` at it. The loader expects the release's own layout
(`img_data/group_N/*.jpg` plus the annotation JSONs) and corrects the images'
180-degree EXIF orientation itself; nothing is preprocessed on disk.

The dataset survey behind the protocol is in [DATASET_NOTES.md](DATASET_NOTES.md):
884 released frames, 838 carrying a non-empty annotation, 9 annotator groups. The
pipeline annotates the 836 images with matching frames. The loader
([src/dataset.py](../src/dataset.py)) and writers ([src/writers.py](../src/writers.py))
round-trip the dataset's own annotation format with zero pixel drift.

## Exact replication in a container

```bash
docker build -t spatial-annotator .          # base image pinned by digest
docker run --rm --gpus all spatial-annotator pytest -q
```

The `Dockerfile` pins Python 3.11, torch 2.5.1+cu121 and SAM2 at commit
`2b90b9f5`, and applies the CUDA-wheel fix described in `requirements.txt`.
Supplementary B of the dissertation records what the built image was checked
against.

### What the container was checked against

Build log with per-stage timings: `outputs/docker/build_summary.txt` (base
image 193 s, system packages 31 s, Python dependencies including SAM2 and the
forced CUDA torch reinstall 328 s).

Inside the built image: `pytest -q` reports 66 passed; torch resolves to
`2.5.1+cu121`; sam2, cv2, numpy, scipy, scikit-learn, Pillow and transformers
all import. `/app` is 19.3 MB, most of it the geometry cache. Absent by
design: the dataset, the credentials file (`.env.example` is the only
environment file shipped), rendered annotations, the failure gallery, the
figures and the video frames.

Full verification record, including the file-by-file integrity scan that
catches a half-written image: `outputs/docker/verification.md`.

## The vision-language arms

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

## The benchmark (Chapter 6)

Runs on Kaggle rather than locally, since REACT++ training needs more than
6 GB. Upload `datasets/spatial_sgg_upload.zip` (built by
`scripts/export_sgg_benchmark.py` and `scripts/export_yolo_det.py`), then
commit the notebooks in `scripts/kaggle/` in order (training in
`notebook_cells.md`, seed replication in `template_seed_replication.ipynb`,
re-evaluation in `template_reeval_group_slices.ipynb`) on a T4 x2 accelerator.
Download each committed version's outputs into `outputs/sgg_benchmark/` and
run `python eval/seed_stats.py`.

## The public validation game

Lives in its own repository, [robot-factcheck](https://github.com/shah-arbisoft/robot-factcheck).
There, `tools/build_validation_set.py` regenerates the claim set and site images
from this repository's caches, and `analysis/score_votes.py` scores the exported
votes sheet. The private answer key never enters the public repository.

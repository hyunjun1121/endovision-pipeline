# EndoVision Pipeline

Lesion-centered 3D mapping of colonoscopy procedures: a hierarchical ensemble
pipeline that turns recorded colonoscopy video into lesion-centered records by
combining topological mapping, lesion segmentation, re-identification, and
local 3D geometry.

This is the research codebase accompanying the article *Lesion-centered 3D
mapping of colonoscopy procedures: validation of a hierarchical ensemble
pipeline on public benchmark videos* and its journal extension *Lesion-centric
topology-aware identity and selective 3D mapping in colonoscopy video*.

## Version history

- **v2.0.0** — journal-extension release. Adds the budgeted keyframe-selection
  layer surfaced as a first-class contribution (utility features and greedy
  selection under an explicit per-track budget), the SAM 2 input-fairness
  experiment module, the term-wise ablation configurations, and the surrogate
  validation analysis, together with core fixes accumulated since v1.0.0
  (including chunked engine execution with the final-chunk merge in the
  Endo3R adapter, which removes the short-chunk crash mode). Configs: `sci_dev*` (development arms and budget grid),
  `sci_test*` (pre-registered test arms), `sci_abl_*` (knock-outs),
  `sci_sam2_fairness` (fairness experiment).
- **v1.0.0** — initial public release accompanying the preprint validation
  (four public videos, 40,245 frames; unbudgeted pipeline).

## Overview

The pipeline is a file-based stage chain. Each stage reads and writes JSONL
registries; no stage calls another directly. A run is the unit of
reproducibility: the merged configuration snapshot and `state.json` are stored
in `runs/<exp_id>/`, and re-execution reads the snapshot only.

| Stage | Module | Role |
|---|---|---|
| s00 | `endovision/stages/s00_frames.py` | frame ingestion and registry seeding |
| s01 | `endovision/stages/s01_topology.py` | global topological mapping |
| s02 | `endovision/stages/s02_lesion.py` | lesion masklet extraction |
| s03 | `endovision/stages/s03_geometry.py` | keyframe selection + local 3D geometry |
| s04 | `endovision/stages/s04_lesion_db.py` | same-lesion grouping into lesion records |
| s05 | `endovision/stages/s05_report.py` | report generation |
| s06 | `endovision/stages/s06_depth_eval.py` | depth evaluation |
| s07 | `endovision/stages/s07_lesion3d_eval.py` | lesion 3D evaluation |

External repositories are never modified or vendored. ColonMapper, SAM 2,
Endo3R, Endo-FM, and VGGT are cloned into `externals/` according to
`externals.json` (which records the exact upstream commits used in the
article) and are accessed only through adapters in `endovision/adapters/`.

## Selection and budgeting (v2)

`endovision/features.py` computes five per-frame observability features, each
normalized to [0, 1] by the fixed reference scales in `configs/default.yaml`:
sharpness (variance of the Laplacian of the grayscale frame), viewing
disparity (cosine distance between the frame's Endo-FM embedding and the
track's reference embedding), mask visibility (lesion-mask area relative to a
reference area), occlusion (mask-area decrease relative to the track median),
and specular reflection (fraction of high-brightness, low-saturation pixels).
`endovision/selection.py` turns these into a signed utility and selects
keyframes greedily under a diversity constraint, a per-track lower bound and
cap, and an explicit per-track budget (`selection:` block of the config).
Selection modes map to the article's arms: `all` = B0, `uniform` = B1, the
default utility greedy = the proposal; the engine swap arm (B2) is the VGGT
configuration. `endovision/parallel.py` provides the chunked unit-dispatch
worker used for the full-scale runs (idempotent per-unit done markers).

## Fairness experiment (v2)

`endovision/fairness.py` implements the Dice and track-discontinuation
metrics of the SAM 2 input-fairness experiment, and
`endovision/datasets/sunseg.py` reads the per-frame ground-truth masks of the
public video-polyp benchmarks used there. The runner configuration is
`configs/sci_sam2_fairness.yaml`.

## Requirements

- Python 3.10+ (validated on 3.10.12, Ubuntu 22.04).
- Unit tests and mock runs need only the core dependencies in
  `requirements.txt` (numpy, opencv-python-headless, PyYAML, Pillow, tqdm) and
  run on CPU, including Windows.
- Real backends additionally require a CUDA GPU environment. The validated
  server stack (NVIDIA RTX 8000, 48 GB; CUDA 12.1 wheels) is documented in the
  comment block of `requirements.txt`: torch 2.4.1+cu121, kornia, scipy,
  scikit-learn, faiss-cpu, timm, transformers, einops, torch-scatter, and each
  external repository's own requirements. Model checkpoints are obtained from
  the respective upstream repositories.

## Installation

```bash
git clone https://github.com/hyunjun1121/endovision-pipeline.git
cd endovision-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_externals.py            # clone all externals
python scripts/setup_externals.py --list     # or inspect first
python scripts/setup_externals.py --only colonmapper sam2
```

## Data

Place datasets under `data/` (paths are set per config). The articles use two
public benchmark datasets, obtained from their original publishers under their
respective licenses:

- **C3VDv2** — CC BY 4.0
- **REAL-Colon** — CC BY-NC-SA 4.0 (non-commercial)

The fairness experiment additionally reads the public MICCAI-VPS and PolypGen
video-polyp sequences. See the articles' Data availability statements for
access details.

## Running

```bash
python scripts/doctor.py --config configs/kci_4video_final.yaml  # environment check
python scripts/run_pipeline.py --config configs/kci_4video_final.yaml
```

Useful flags of `run_pipeline.py`:

- `--run runs/<exp_id>` — resume an existing run from its snapshot;
- `--stages 0,2,3` / `--until N` — run a subset of stages;
- `--exp-id NAME` — label the run directory;
- `--make-synthetic` — synthetic smoke run without datasets or GPUs.

Config names retain the internal experiment identifiers used during
development. `configs/kci_4video_final.yaml` is the four-video preprint
configuration; the journal-extension evaluation is reproduced by the
`configs/sci_dev*` development family (arms B0/B1/B2 and the 3/6/12/24
keyframe budget grid), the pre-registered test arms `configs/sci_test.yaml`
with `sci_test_b0/b1.yaml`, the knock-outs `configs/sci_abl_*.yaml`
(individually seeded via `scripts/seed_run.py`), and the fairness experiment
`configs/sci_sam2_fairness.yaml`; `scripts/analyze_surrogate.py` performs the
surrogate-validation analysis.

Tests (CPU, no datasets required):

```bash
pytest -q
```

## Third-party components

| Component | Upstream | License | Role |
|---|---|---|---|
| ColonMapper | github.com/jmorlana/ColonMapper | AGPL-3.0 | global topological mapping |
| SAM 2 | github.com/facebookresearch/sam2 | Apache-2.0 | lesion masklets (video predictor) |
| Endo3R | github.com/wrld/Endo3R | MIT | local geometry engine (depth, pose, pointmap) |
| Endo-FM | github.com/med-air/Endo-FM | Apache-2.0 | re-identification embeddings |
| VGGT | github.com/facebookresearch/vggt | code: VGG License / weights: CC BY-NC 4.0 | optional N-view baseline (ablation) |

## License

This repository is licensed under the **GNU AGPL v3.0** (see `LICENSE`). The
AGPL was chosen because ColonMapper, itself AGPL-3.0, is used in-process
through the adapter layer. Each external repository keeps its own license; it
is downloaded, not redistributed, by `scripts/setup_externals.py`.

## Citation

DOI-archived releases of this repository are available on Zenodo. If you use
this code, please cite both the associated article and the Zenodo release of
the version you used.

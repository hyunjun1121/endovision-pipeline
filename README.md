# EndoVision Pipeline

Lesion-centered 3D mapping of colonoscopy procedures: a hierarchical ensemble
pipeline that turns recorded colonoscopy video into lesion-centered records by
combining topological mapping, lesion segmentation, re-identification, and
local 3D geometry.

This is the research codebase accompanying the article *Lesion-centered 3D
mapping of colonoscopy procedures: validation of a hierarchical ensemble
pipeline on public benchmark videos*.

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
| s03 | `endovision/stages/s03_geometry.py` | local 3D geometry |
| s04 | `endovision/stages/s04_lesion_db.py` | same-lesion grouping into lesion records |
| s05 | `endovision/stages/s05_report.py` | report generation |
| s06 | `endovision/stages/s06_depth_eval.py` | depth evaluation |
| s07 | `endovision/stages/s07_lesion3d_eval.py` | lesion 3D evaluation |

External repositories are never modified or vendored. ColonMapper, SAM 2,
Endo3R, Endo-FM, and VGGT are cloned into `externals/` according to
`externals.json` (which records the exact upstream commits used in the
article) and are accessed only through adapters in `endovision/adapters/`.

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

Place datasets under `data/` (paths are set per config). The article uses two
public benchmark datasets, obtained from their original publishers under their
respective licenses:

- **C3VDv2** — CC BY 4.0
- **REAL-Colon** — CC BY-NC-SA 4.0 (non-commercial)

See the article's Data availability statement for access details.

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
development; `configs/kci_4video_final.yaml` is the final four-video pilot
configuration reported in the article, and the remaining configs document the
ablations and mock/dev runs.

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

DOI-archived releases of this repository are available on Zenodo:

- v1.0.0 release: [10.5281/zenodo.22136766](https://doi.org/10.5281/zenodo.22136766)
- All versions (concept DOI): [10.5281/zenodo.22136765](https://doi.org/10.5281/zenodo.22136765)

If you use this code, please cite both the associated article and the Zenodo
release:

```bibtex
@software{kim2026endovision,
  author    = {Kim, Hyunjun and Na, Hyeonwoo and Lee, Jaewoo},
  title     = {{EndoVision pipeline}: lesion-centered {3D} mapping of colonoscopy procedures},
  year      = {2026},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22136766},
  url       = {https://doi.org/10.5281/zenodo.22136766}
}
```

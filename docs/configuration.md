**English** · [简体中文](configuration.zh-CN.md)   |   [Documentation](README.md)

# Configuration Guide

## Standalone scripts and generic classifier

For `python -m prism.pipeline`, start with [run.yaml](run-pipeline.md). The modular `gene_calling*.yaml` files below configure the generic classifier. Editing them does not select a run profile.

PRISM uses YAML configuration files for the **readout** and **gene calling** stages. **Cell segmentation** is configured in Python (no YAML). Configuration files live in `configs/`:

```
configs/
├── readout.yaml                  # Spot detection + intensity readout
├── gene_calling.yaml             # Gene-calling loader (selects modules + overrides)
├── generic/gene_calling_base.yaml        # Shared gene-calling params (channel correction, codebook, panel, features)
├── generic/gene_calling_gmm.yaml         # GMM method parameters
├── generic/gene_calling_full.yaml        # Variant preset
├── generic/gene_calling_spherical.yaml   # Variant preset (spherical covariance)
└── codebooks/
    └── prism30.csv               # PRISM30 codebook
```

> Image-processing configuration (stitching, registration, illumination correction) lives in the companion `spatial_img_core` package, not in this repo.

---

## 1. Readout Configuration (`readout.yaml`)

Used by `scripts/readout.py`. The `RUN_ID` is passed on the command line; everything else comes from this file.

```yaml
# Base directory for processed data; outputs go to BASE_DIR / "{RUN_ID}_processed"
base_dir: "/path/to/processed"

# Input channels. `file` is the stitched TIFF under stitched/, named by upstream
# acquisition; `name` is the column PRISM emits and the key gene calling looks up
# in channel_correction.channels.  Omit `name` to fall back to the file stem.
channels:
  - {file: cyc_1_cy5.tif,   name: chn03}   # Cy5,   excitation 628 nm
  - {file: cyc_1_TxRed.tif, name: chn01}   # TxRed, excitation 586 nm
  - {file: cyc_1_cy3.tif,   name: chn04}   # Cy3,   excitation 531 nm
  - {file: cyc_1_FAM.tif,   name: chn02}   # FAM,   excitation 485 nm

# Spot detection
detection_method: spotiflow   # spotiflow (default) | gaussian_tophat | tophat
detection_prob_thresh:        # spotiflow threshold; null uses the model default
device:                       # torch device; null auto-selects cuda when available
detection_snr:                # per-channel-name SNR for the traditional methods
  chn03: 3.0
  chn01: 3.0
  chn04: 3.0
  chn02: 3.0

# Intensity reading (tophat + local max)
tophat_radius: 3
search_radius: 1              # 3x3 max

# Deduplication
dedup_threshold: 2           # pixels

# Block processing
block_size: [2048, 2048]
block_overlap: [64, 64]

# Parallel workers
n_workers: 4
```

**Parameter notes**:
- `base_dir`: root that contains `<RUN_ID>_processed/`. Edit this for your machine.
- `channels`: one stitched TIFF per channel. `file` is what upstream acquisition wrote; `name` is the column PRISM emits into `intensity.csv` and the key gene calling resolves against `channel_correction.channels` in `gene_calling_base.yaml` — the two must agree or the handoff fails. Keeping them separate means you never have to rename acquisition output. The older `channel_files:` form (a bare filename list, column name = file stem) still loads.
- `detection_method`: `spotiflow` is the deep-learning default. `gaussian_tophat` / `tophat` are CPU-friendly traditional fallbacks that use `detection_snr` and `tophat_radius`.
- `detection_prob_thresh` / `device`: spotiflow only. Leave `device` unset to auto-select CUDA when available and fall back to CPU — a GPU is not required. `detection_prob_thresh` lowers the detection threshold (the lab default for PRISM runs is `0.01`, paired with a downstream intensity filter).
- `block_size` / `block_overlap`: large stitched images are processed block-by-block; overlap avoids edge effects. `n_workers` sets process-pool parallelism.

**Stitched layouts**: `readout.py` reads `stitched/` in any of three layouts and picks the one present: a single `mosaic.ome.tif` (finalized output of current stitching), a `mosaic.ome.zarr` store (stitching still in progress), or one `cyc_<cycle>_<channel>.tif` per channel (older runs). The channel filenames above are written the same way for all three; on a mosaic, `cyc_1_cy5.tif` selects cycle 1, channel `cy5` inside it, so the name must follow the `cyc_<cycle>_<channel>.tif` pattern. If both a mosaic and per-channel TIFFs are present, the mosaic is read. Mosaics need the `mosaic` extra (`pip install -e ".[mosaic]"`).

---

## 2. Gene Calling Configuration (modular)

Gene calling is config-driven and modular. `gene_calling.yaml` lists the modules to load and any overrides:

```yaml
# gene_calling.yaml
config_modules:
  - generic/gene_calling_base.yaml
  - generic/gene_calling_gmm.yaml

overrides:
  # e.g. classification:
  #        gmm:
  #          covariance_type: spherical
```

Variant presets such as `gene_calling_spherical.yaml` and `gene_calling_full.yaml` simply load the same base/method modules with different `overrides`.

### Method selection

The classification method is set under `classification.method`:

| Method | Status | Notes |
|---|---|---|
| `gmm` | **default** | Gaussian Mixture Model decoding (`gene_calling_gmm.yaml`) |
| `codebook_gmm` | supported | GMM constrained by a codebook (`codebook.path`) |
| `postcode` | **experimental** | Probabilistic decoding; opt-in. Requires the vendored PoSTcode package and a `postcode:` config section. See the [Installation Guide](installation.md). |

### Channel correction (`gene_calling_base.yaml`)

Applies to the canonical `chnNN` columns and uses a 4×4 linear unmixing matrix to remove spectral crosstalk / FRET. The default is the identity matrix (no correction); use `scripts/calibrate_channels.py` to estimate the matrix from calibration experiments.

```yaml
channel_correction:
  channels:
    chn03: {fluorophore: chn03,   excitation_nm: 628, emission_nm: 670, role: color}
    chn01: {fluorophore: chn01, excitation_nm: 586, emission_nm: 615, role: color}
    chn04: {fluorophore: chn04,   excitation_nm: 531, emission_nm: 550, role: layer}
    chn02: {fluorophore: chn02,   excitation_nm: 485, emission_nm: 520, role: color}

  # corrected = raw @ M^T  (column order follows channels above)
  transform_matrix:
    - [1.0, 0.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0, 0.0]
    - [0.0, 0.0, 1.0, 0.0]
    - [0.0, 0.0, 0.0, 1.0]
  clip_negative: true
```

The `role` field distinguishes **color** channels (encode the barcode hue) from the **layer** channel (encodes intensity stratification).

### Codebook & panel

```yaml
codebook:
  path: codebooks/prism30.csv   # relative to the config directory

prism_panel:
  type: "PRISM30"               # PRISM30, PRISM31, PRISM45, PRISM46, PRISM63, PRISM64
  num_per_layer: 15
  g_layer_num: 2
  total_components: 30
  channel_grading:
    color_channels: 5
    layer_channel: 2
```

### GMM parameters (`gene_calling_gmm.yaml`)

```yaml
classification:
  method: "gmm"
  gmm:
    covariance_type: "diag"     # full | tied | diag | spherical
    use_4d_ratios_only: true
    max_iter: 100
    tol: 1e-3
    random_state: 42
    initialization:
      method: "kmeans"
      n_init: 10
```

See `gene_calling_base.yaml` for the full set of feature-extraction, evaluation, and visualization options.

---

## 3. Cell Segmentation Configuration

Cell segmentation has **no YAML file**. Parameters are defined by the `SegmentationConfig` class in `prism/cell_segmentation/segmentation_config.py`, and the common ones are exposed as `scripts/segment_dapi.py` command-line flags:

```bash
python scripts/segment_dapi.py EXAMPLE \
    --base-dir /path/to/processed \
    --nucleus-image cyc_1_DAPI.tif \
    --method auto \           # watershed | stardist | auto
    --dimension auto          # 2d | 3d | auto
```

`SegmentationConfig` holds `watershed_params`, `stardist_2d_params`, `stardist_3d_params`, and `general_params`. To change advanced parameters (block size, minimum cell size, StarDist model name, etc.), edit the class or construct it in your own script.

---

## Configuration Usage

The gene-calling pipeline loads and merges modular configs for you:

```python
from prism.gene_calling.pipeline import SignalClassificationPipeline

# Loads gene_calling.yaml, merges its config_modules + overrides
pipeline = SignalClassificationPipeline(config_path="configs/gene_calling.yaml")
```

The readout script loads `readout.yaml` directly from its `--config-dir` (default `configs/`).

---

## Best Practices

- **Version-control your configs** and document parameter changes in the [changelog](changelog.md).
- **Start from the defaults**, then tune on a small crop before processing a full run.
- For poor spot detection, adjust `detection_method` / `detection_snr` / `tophat_radius` in `readout.yaml`.
- For channel crosstalk, re-estimate `transform_matrix` with `scripts/calibrate_channels.py` rather than hand-editing.
- For memory pressure on large images, reduce `block_size` or `n_workers` in `readout.yaml`.

**English** · [简体中文](data-architecture.zh-CN.md)   |   [Documentation](README.md)

# Data Architecture

## Overview

This document describes the data structure and organization requirements for PRISM processing. Understanding the data architecture is crucial for successful analysis.

> **Note**: directories `focal_stacked/`, `background_corrected/`, `resized/`, `registered/`, `stitched/` are produced by the companion package `spatial_img_core` (upstream image processing; **not yet public** — request access at huanglab111@gmail.com). PRISM reads from `stitched/` and writes only `readout/`, `segmented/`, `visualization/`.

## Raw Data Structure

### Directory Organization

Raw data should be organized in the following structure:

```shell
Raw data root
├─RUN_ID1
│  └─cyc1
│     ├─C001-T0001-cy3-Z000.tif
│     ├─C001-T0001-cy3-Z001.tif
│     ├─...
│     ├─C001-T0004-FAM-Z006.tif
│     ├─...
│     └─C001-T0108-TxRed-Z008.tif
├─RUN_ID2
├─...
└─RUN_IDN
```

### File Naming Convention

The raw image files follow this naming pattern:
```
C{channel}-T{tile}-{fluorophore}-Z{z_slice}.tif
```

Where:
- `channel`: Channel number (e.g., C001, C002)
- `tile`: Tile number (e.g., T0001, T0002)
- `fluorophore`: Fluorophore name (cy3, cy5, FAM, TxRed)
- `z_slice`: Z-slice number (e.g., Z000, Z001)

### Example File Names
- `C001-T0001-cy3-Z000.tif`: Channel 1, Tile 1, cy3 fluorophore, Z-slice 0
- `C001-T0004-FAM-Z006.tif`: Channel 1, Tile 4, FAM fluorophore, Z-slice 6
- `C001-T0108-TxRed-Z008.tif`: Channel 1, Tile 108, TxRed fluorophore, Z-slice 8

## Processed Data Structure

### Directory Organization

Processed data is automatically organized in the following structure:

```shell
Output root
├─RUN_ID1_processed        # auto-created
│  ├─focal_stacked         # auto-created
│  ├─background_corrected  # auto-created, deleted after image processing
│  ├─resized               # auto-created, deleted after image processing
│  ├─registered            # auto-created
│  ├─stitched              # auto-created
│  ├─segmented             # auto-created
│  └─readout               # auto-created
├─RUN_ID2_processed        # auto-created
├─...
└─RUN_IDN_processed        # auto-created
```

### Directory Descriptions

#### Image Processing Directories (produced by `spatial_img_core`)
- `focal_stacked/`: Focal-stacked tiles
- `background_corrected/`: Illumination-corrected tiles (temporary by default)
- `resized/`: Resized tiles (temporary by default)
- `registered/`: Cross-cycle / cross-channel registered tiles
- `stitched/`: Final stitched mosaic (or, for older runs, per-channel TIFFs) — the input PRISM expects

#### Analysis Directories (written by PRISM)
- `readout/`: Spot detection and intensity measurement results
- `segmented/`: Cell segmentation results
- `visualization/`: Output figures and visualizations

### File Contents

#### Stitched Directory
Contains the final stitched images for every channel (cy5, TxRed, cy3, FAM, plus DAPI), in one of three layouts. PRISM reads whichever is present, and the mosaic when more than one is:
- `mosaic.ome.tif`: current stitching output once finalized. One pyramidal, tiled, zstd-compressed OME-TIFF holding all channels
- `mosaic.ome.zarr/`: the same content as an OME-Zarr (NGFF 0.4) store, while stitching is still in progress
- `cyc_1_cy5.tif`, `cyc_1_TxRed.tif`, `cyc_1_cy3.tif`, `cyc_1_FAM.tif`, `cyc_1_DAPI.tif`: one uncompressed TIFF per channel, written by older stitching versions

Configs name channels `cyc_<cycle>_<channel>.tif` in all three layouts; on a mosaic the name selects that cycle and channel inside it. Reading a mosaic needs the `mosaic` extra (`zarr`, `imagecodecs`).

#### Readout Directory
Contains spot-detection, intensity, and gene-calling results:
- `position.csv`: spot coordinates (`index`, `Y`, `X`) — from `readout.py`
- `intensity.csv`: per-channel raw intensities (`index` + one column per channel) — from `readout.py`
- `mapping_suggested.csv` (assisted), `mapping_automatic.csv` (automatic), `mapping_gmm.csv` (legacy): per-spot gene assignments and probabilities — from the configured run driver
- `channel_manifest.json`: channel identities and acquisition metadata for v2 PRISM runs
- `readout_params.yaml`: run parameters. The detection log lives in `../logs/readout/readout.log`.

#### Segmented Directory
Contains cell-segmentation results:
- `*_centroids.csv`: nucleus centroids (`Y`, `X`; `Z` for 3D) — from `segment_dapi.py`
- `*_labels.tif`: nucleus label image — from `segment_dapi.py`

The cell-by-gene **expression matrix** (assigning RNA spots to nearest nuclei) is built downstream in `notebooks/cell_typing_and_analysis.ipynb`, not by `segment_dapi.py`.

## Configuration Variables

### Directory Path Variables

The following variables are used in the code to define directory paths:

```python
# Upstream (populated by spatial_img_core)
dest_dir = BASE_DIR / f'{RUN_ID}_processed' # processed data root
aif_dir  = dest_dir / 'focal_stacked'       # spatial_img_core
sdc_dir  = dest_dir / 'background_corrected'# spatial_img_core (temporary)
rsz_dir  = dest_dir / 'resized'             # spatial_img_core (temporary)
rgs_dir  = dest_dir / 'registered'          # spatial_img_core
stc_dir  = dest_dir / 'stitched'            # spatial_img_core

# PRISM (this repo) — reads stitched/, writes the rest
src_dir    = BASE_DIR / f'{RUN_ID}_processed'
stc_dir    = src_dir / 'stitched'           # input to readout
read_dir   = src_dir / 'readout'            # scripts/readout.py
seg_dir    = src_dir / 'segmented'          # scripts/segment_dapi.py
visual_dir = src_dir / 'visualization'      # figures
```

## Data Requirements

### File Formats
- **Input**: a stitched OME-TIFF (`mosaic.ome.tif`) or OME-Zarr store (`mosaic.ome.zarr`), or per-channel TIFF files (.tif)
- **Output**: CSV files (.csv) for data, YAML files (.yaml) for configuration

### Image Specifications
- **Bit Depth**: 16-bit recommended
- **Channels**: all channels in one mosaic, or one TIFF per channel
- **Compression**: zstd for the mosaics; per-channel TIFFs must be uncompressed (readout memory-maps them)

### Storage Requirements
- **Temporary Space**: At least 2x the size of raw data
- **Final Storage**: Approximately 10-20% of raw data size
- **Processing Space**: Additional 50% for intermediate files

## Data Flow

### Processing Pipeline
1. **Raw Images → `stitched/`** — handled upstream by `spatial_img_core` (companion package, not yet public): focal stacking → illumination correction → resize → registration → stitching.
2. **Stitched Images → `readout/position.csv` + `intensity.csv`** — `python -m prism.pipeline --config run.yaml --stage readout`.
3. **Post-readout processing** — `python -m prism.pipeline --config run.yaml --stage calling`. The default writes `readout/mapping_suggested.csv`. Review it before using the output.
4. **DAPI → `segmented/*_centroids.csv`** — `scripts/segment_dapi.py`.
5. **Reviewed target calls and nuclear centroids** — assign spots to cells, excluding `Other`, before constructing an expression matrix.

### File Dependencies
- Spot detection requires stitched images
- Gene calling requires readout results
- DAPI segmentation requires the nuclear image
- Expression matrix requires both gene calling and cell segmentation results

## Best Practices

### Data Organization
1. Use consistent RUN_ID naming
2. Keep raw and processed data separate
3. Maintain directory structure integrity
4. Regular cleanup of temporary files

### Performance Optimization
1. Use SSD storage for temporary files
2. Ensure sufficient disk space
3. Monitor disk usage during processing
4. Clean up intermediate files after completion

### Backup Strategy
1. Backup raw data before processing
2. Keep processed results in separate location
3. Version control configuration files
4. Document processing parameters

## Troubleshooting

### Common Issues
1. **Missing Files**: Check file naming convention
2. **Path Errors**: Verify directory structure
3. **Permission Issues**: Check file permissions
4. **Disk Space**: Monitor available storage

### Validation
1. Verify file counts in each directory
2. Check file sizes and formats
3. Validate directory structure
4. Test file accessibility

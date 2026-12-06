# Quick Start

PRISM is the **post-stitching** half of the pipeline: `readout` → `gene_calling` → `cell_segmentation` → `analysis`. For the pipeline overview and diagram, see the [main README](../README.md); for sample-data downloads, see [Data Sources](../README.md#data-sources).

Install the package first — see the [Installation Guide](installation.md). All commands below run from the repository root.

## Option A: Start from Stitched Images (Recommended for Beginners)

**Prerequisites:**
- Download sample data from Zenodo (e.g. [MouseEmbryo](https://zenodo.org/records/13219763)); see [Data Sources](../README.md#data-sources) for the full list.
- Organize data according to [Data Architecture](data-architecture.md): stitched images under `<RUN_ID>_processed/stitched/`, either one `mosaic.ome.tif` / `mosaic.ome.zarr` (current stitching output; needs `pip install -e ".[mosaic]"`) or one TIFF per channel.

**Workflow Steps:**

1. Prepare an acquisition profile and a run config. See [Run PRISM](run-pipeline.md) for examples from stitched images or existing raw spot tables.
2. Run the configured workflow.

   ```bash
   python -m prism.pipeline --config run.yaml
   ```

   Readout, per-spot mapping and QC appear in `readout/`. The GMM mapping is `readout/mapping_gmm.csv`. Use the [manual gating option](manual_gating.md) when you need to draw polygons on the colour-space plots.
3. Use [the segmentation and downstream steps](detailed-usage.md) for DAPI nuclei and cell-by-gene analysis.

## Option B: Start from Raw Unstitched Images (Full Pipeline)

PRISM does not ship an in-tree image-processing layer. For raw → stitched output (focal stacking, illumination correction, registration, pcorr_bigstitcher / MIST stitching, AIRLOCALIZE), use the companion `spatial_img_core` package (**not yet public** — request access at **huanglab111@gmail.com**). Once stitched images land under `<RUN_ID>_processed/stitched/`, continue with **Option A** above.

## Next Steps

- View [Detailed Usage Guide](detailed-usage.md) for comprehensive workflow instructions
- Understand [Data Architecture](data-architecture.md) requirements
- Refer to [Installation Guide](installation.md) for environment setup
- Explore [Configuration Guide](configuration.md) for parameter customization

**English** · [简体中文](README.zh-CN.md)   |   [Documentation](docs/README.md)

# PRISM Code

[Choose a codebook and layer design](docs/codebooks.md) · PRISM30, 31, 45, 46, 63, 64

PRISM30 defaults to [assisted review](docs/review.md). Manual mode skips GMM. Automatic mode runs unattended. Review mappings retain unassigned spots as `Other`.

PRISM identifies RNA molecules from colour and intensity measurements in a single imaging round. This repository starts with stitched images or raw per-spot intensities and produces spot assignments, diagnostic plots and quality reports. DAPI segmentation is a separate step.

[Paper in Nature Biotechnology](https://doi.org/10.1038/s41587-025-02883-7) · [Preprint](https://doi.org/10.1101/2024.06.29.601330) · [Documentation](docs/README.md) · [Changelog](docs/changelog.md)

## Try PRISM30

The example uses [publication numbering](docs/run-pipeline.md#publication-numbering). Check the slot order before reusing an earlier panel.

Use Python 3.10+ in a dedicated environment. This synthetic example runs without microscopy data or a GPU.

```bash
git clone https://github.com/HuangLab-PKU/PRISM-Code
cd PRISM-Code
python -m pip install -e .
python -m examples.prism30_demo prism_demo
python -m prism.pipeline --config prism_demo/run.yaml --run-id DEMO
```

Open `prism_demo/DEMO_processed/readout/` to inspect `mapping_suggested.csv`, `validation.json` and 13 diagnostic plots including four gate images in `figures/`. The [quick start](docs/quick-start.md) explains the expected results.

[Follow the image-to-manual walkthrough](docs/walkthrough.md) to test detection, gating, mask replay and segmentation.

## Choose a starting point

| Input or goal | Next step |
| --- | --- |
| Saved raw intensities | [Map columns and import tables](docs/run-pipeline.md#import-saved-raw-intensities) into a fresh run. |
| Stitched channels or OME mosaic | [Install the relevant extras](docs/installation.md) and [configure detection](docs/run-pipeline.md#start-from-stitched-images). |
| Existing calls | Review [QC](docs/qc.md) and optionally [draw gates](docs/manual_gating.md). |
| Raw tiles | Stitch upstream with `spatial_img_core` (access on request) or prepare a [supported layout](docs/data-architecture.md). |
| Paper-era workflows | Use the [publication tag](https://github.com/HuangLab-PKU/PRISM-Code/tree/publication-NBT-tag) with its matching instructions. |

## Repository guide

- **Run and review** — [configured runs](docs/run-pipeline.md), [browser GUI and mask import](docs/manual_gating.md), [output files](docs/output_layout.md).
- **Adapt a run** — [configuration files](configs/), [individual stages](scripts/README.md) and [notebook guide](notebooks/README.md).
- **Develop** — [Python package](prism/), [synthetic example](examples/prism30_demo.py) and [tests](tests/).
- **Revisit older workflows** — [archived scripts and replacements](archive/README.md). Package-level `legacy/` modules remain available for existing imports.

## Data Sources

Stitched raw images are provided on zenodo.org, download based on your needs:

1. [MouseEmbryo](https://zenodo.org/records/13219763)
2. [HCC](https://zenodo.org/records/13208941)
3. [MouseBrain3D](https://zenodo.org/records/12673246)
4. [Cell typing and Analysis](https://zenodo.org/records/12755414)

We also provide **HCC2D** unstitched raw images on [PKU NetDisk](https://disk.pku.edu.cn/link/AA83FADBB90EB14BAE8E9DE5889E94AFF9).

**For more raw data, contact us: huanglab111@gmail.com.**

## Additional Resources

- For image acquisition (focal stacking, illumination correction, registration, stitching): `spatial_img_core` — not yet public, request access at **huanglab111@gmail.com**
- For probe design: [probe_designer](https://github.com/tangmc0210/probe_designer)
- For 3D segmentation: [StarDist](https://github.com/stardist/stardist)
- For 3D spot detection: [AIRLOCALIZE](https://github.com/timotheelionnet/AIRLOCALIZE) (invoked through `spatial_img_core`)

For questions or support, contact us at: **huanglab111@gmail.com**

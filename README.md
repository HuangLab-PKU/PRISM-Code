**English** · [简体中文](README.zh-CN.md)   |   [Documentation](docs/README.md)

# PRISM Code

PRISM maps individual RNA molecules in tissue. The [published method](https://doi.org/10.1038/s41587-025-02883-7) uses combinations of fluorescence colour and intensity to distinguish up to 64 RNA targets in a single imaging round on a conventional microscope.

This software turns **stitched images or per-spot intensities and coordinates** into a spatial map of RNA identities. It detects spots when starting from images, decodes each spot against the experimental panel and keeps its position and ID. You can inspect the calls in a browser, save your gates and replay them. Cell segmentation is optional and happens separately.

[Quick start](docs/quick-start.md) · [Image-to-manual walkthrough](docs/walkthrough.md) · [Panel designs](docs/codebooks.md) · [Changelog](docs/changelog.md)

## How a spot gets its identity

In the default PRISM30 design, the relative intensities of red, yellow and blue place each spot in a triangle. The green signal relative to their sum separates two layers. Each layer contains 15 expected clusters.

![Two peaks in the green ratio separate two triangles with 15 clusters each. The blue corners are PR9 and PR24.](docs/assets/prism30.png)

*6,000 synthetic spots from the [demo](examples/panel_demo.py). The blue corner is PR9 in the low-G layer and PR24 in the high-G layer. The [codebook](docs/run-pipeline.md#publication-numbering) defines these slots. Your panel specifies the gene assigned to each slot.*

For real samples, inspect the separation between layers and the shape of each cloud before counting molecules. In [assisted mode](docs/review.md) the software proposes gates for review. You can start with blank gates in `manual` mode or run unattended in `automatic` mode. Unassigned spots retain their coordinates and are marked `Other` (`probe=0`).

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

Open `prism_demo/DEMO_processed/readout/`. Check for 6,000 spots in `validation.json`, then inspect `figures/ColorSpace_3view.png` and the layer density plots. At this point `mapping_suggested.csv` is a draft. Start the [gate editor](docs/manual_gating.md) with the following command.

```bash
python -m prism.gating --config prism_demo/run.yaml serve --port 8765
```

Open the editor on localhost port 8765. Inspect and export the gates, then [finalize the reviewed run](docs/review.md#review-and-export) to produce `mapping_manual.csv`. Count rows with `probe > 0` for target analyses.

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

[Mouse embryo](https://zenodo.org/records/13219763) · [Hepatocellular carcinoma](https://zenodo.org/records/13208941) · [3D mouse brain](https://zenodo.org/records/12673246) · [Cell typing and analysis](https://zenodo.org/records/12755414) · [Unstitched HCC2D images](https://disk.pku.edu.cn/link/AA83FADBB90EB14BAE8E9DE5889E94AFF9)

## Additional Resources

- For image acquisition (focal stacking, illumination correction, registration, stitching): `spatial_img_core` — not yet public, request access at **huanglab111@gmail.com**
- For probe design: [probe_designer](https://github.com/tangmc0210/probe_designer)
- For 3D segmentation: [StarDist](https://github.com/stardist/stardist)
- For 3D spot detection: [AIRLOCALIZE](https://github.com/timotheelionnet/AIRLOCALIZE) (invoked through `spatial_img_core`)

For questions or support, contact us at: **huanglab111@gmail.com**

## PRISM · Nature Biotechnology

Chang et al. [High-plex spatial RNA imaging in one round with conventional microscopes using color-intensity barcodes](https://doi.org/10.1038/s41587-025-02883-7) · [bioRxiv](https://doi.org/10.1101/2024.06.29.601330)

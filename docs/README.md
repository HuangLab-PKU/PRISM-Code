**English** · [简体中文](README.zh-CN.md)

# PRISM documentation

[Choose a codebook and layer design](codebooks.md) · PRISM30, 31, 45, 46, 63, 64

PRISM30 defaults to [assisted review](review.md). Manual mode skips GMM. Automatic mode runs unattended. Review mappings retain unassigned spots as `Other`.

## Start here

[Stitched images to manual calls](walkthrough.md) walks through detection, QC, browser review, offline replay and segmentation.

- [Quick start](quick-start.md) runs PRISM30 on synthetic raw intensities and lists the expected outputs.
- [Installation](installation.md) lists the optional dependencies for each input and backend.
- [Run PRISM](run-pipeline.md) covers profile choice, panel format, raw table import, stitched images and resume.

## Prepare and review a run

| Task | Guide |
| --- | --- |
| Identify channels and calibration | [Acquisition profiles](acquisition-profile.md) |
| Arrange input files | [Data architecture](data-architecture.md) |
| Find mappings, counts and checkpoints | [Output layout](output_layout.md) |
| Review automatic reports | [Quality control](qc.md) |
| Inspect layers and draw polygons | [Manual gating](manual_gating.md) |
| Run individual stages or segmentation | [Detailed usage](detailed-usage.md) |
| Tune standalone scripts and the generic classifier | [Configuration](configuration.md) |

Consult the [script index](../scripts/README.md), [notebook guide](../notebooks/README.md) and [archive](../archive/README.md) for historical commands and current replacements.

See the [changelog](changelog.md) and [profile integration record](pipeline_refactor.md) for version history. The [project README](../README.md) links to the paper, sample datasets and support.

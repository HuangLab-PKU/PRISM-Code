**English** · [简体中文](README.zh-CN.md)   |   [Documentation](../docs/README.md)

# Historical scripts

The twelve files formerly under `scripts/legacy/` are preserved byte for byte in [scripts](scripts/). They depend on historical layouts and some import modules that are no longer shipped. [HISTORY.md](scripts/HISTORY.md) describes those old versions.

| Historical entry | Current route |
| --- | --- |
| Multi-channel readout, detection and training scripts | [Stitched readout](../docs/run-pipeline.md#start-from-stitched-images). Model training is separate. |
| Numbered calling scripts and pipeline wrappers | [Configured profiles](../docs/run-pipeline.md) |
| Desktop GUI | [Browser editor and PNG masks](../docs/manual_gating.md) |
| 2D and 3D segmentation scripts | [Stage commands](../scripts/README.md) |

For a collaborator using the previous paths, see the [pre-move tree](https://github.com/HuangLab-PKU/PRISM-Code/tree/d85b112/scripts/legacy). For paper-era code, use the [publication tag](https://github.com/HuangLab-PKU/PRISM-Code/tree/publication-NBT-tag) with its matching environment. Do not mix historical checkpoint files with a fresh run.

**English** · [简体中文](README.zh-CN.md)   |   [Documentation](../docs/README.md)

# Notebook guide

For a runnable example with generated data, start with [PRISM46](../docs/quick-start.md). These notebooks capture individual analyses and may assume local paths, older table schemas or additional packages.

| Notebook group | Scope |
| --- | --- |
| `gene_calling_GMM*`, `gene_calling_manual_2d`, `gene_calling_mask_selection` | Historical interactive calling. Some cells import the former `lib` or `src` tree. For new work use [manual review](../docs/manual_gating.md). |
| `multi_channel_readout_3d_confocal`, `readout_gene_calling_*` | Acquisition-specific examples. Check the input channels, dimensions and paths first. |
| `cell_segment_QC`, `gene_calling_QC` | Exploratory QC. Configured runs generate [reports](../docs/qc.md) automatically. |
| `cell_typing_and_analysis`, `co-expression_analysis` | Downstream analyses requiring separate analysis utilities and data. Verify columns before using a new mapping. |

The [publication tag](https://github.com/HuangLab-PKU/PRISM-Code/tree/publication-NBT-tag) retains the original software layout.

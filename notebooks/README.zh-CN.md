[English](README.md) · **简体中文**   |   [文档首页](../docs/README.zh-CN.md)

# Notebook 使用范围

可直接运行的示例见[快速开始](../docs/quick-start.zh-CN.md)。这些 Notebook 记录特定分析，可能依赖额外的软件、表结构和本地路径。

- `gene_calling_GMM*`、`gene_calling_manual_2d` 和 `gene_calling_mask_selection` 为历史交互流程，部分单元依赖旧 `lib` 或 `src`。新任务请用[手圈页面](../docs/manual_gating.zh-CN.md)。
- `multi_channel_readout_3d_confocal` 和 `readout_gene_calling_*` 为采集相关示例，先核对通道与维度。
- `cell_segment_QC` 和 `gene_calling_QC` 用于探索性复核。主流程已有[自动质控](../docs/qc.zh-CN.md)。
- `cell_typing_and_analysis` 和 `co-expression_analysis` 需独立分析依赖。

原始布局见[论文版本](https://github.com/HuangLab-PKU/PRISM-Code/tree/publication-NBT-tag)。

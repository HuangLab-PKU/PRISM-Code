[English](output_layout.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 输出目录

PRISM30 默认使用[辅助复核](review.zh-CN.md)。手圈可完全跳过 GMM，自动模式可独立运行。新方案保留全部点，未选中点为 `Other`。

所有路径均相对于 `base_dir/<RUN_ID>_processed/`。

| 目录 | 用途 |
| --- | --- |
| `stitched/` | 输入的拼接图像 |
| `readout/` | `position.csv`、`intensity.csv`、`mapping_suggested.csv`（辅助）、`mapping_automatic.csv`（自动）、`mapping_gmm.csv`（旧版）、`calling_summary.yaml`、`validation.json` 和两组 QC 报告。VIS 使用 `mapping_postcode.csv` |
| `readout/figures/` | 分层图、`layer_figures.yaml`、颜色空间与计数等[质控图](qc.zh-CN.md) |
| `logs/readout/` | 检测日志 `readout.log` |
| `logs/prism30/` | 阶段记录、计数表 `gene_counts.csv`。其他方案按 `prism31`、`prism46`、`prism64` 或 `vis` 分开 |
| `archive/prism30_intermediates/` | 含颜色空间坐标的 `intensity_labeled.csv`。其他 PRISM 方案使用对应目录。手圈复核仍需此表 |
| `segmented/` | 独立下游流程输出的核、掩膜、点归属与表达矩阵 |

历史 `spots_called.csv` 仅用于兼容读取。保留原始输入、配置及来源记录。按原版本恢复旧检查点，或者把未经转换的点表导入全新目录。

可选的密度图、`density_Q20_qc.png`、`density_Q20_qc.json` 和 `density_Q20_all.tif` 需要相应的空间数据和依赖。不要把这类交付文件与默认的逐槽位空间总览混淆。

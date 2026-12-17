[English](detailed-usage.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 分阶段使用

PRISM30 默认使用[辅助复核](review.zh-CN.md)。手圈可完全跳过 GMM，自动模式可独立运行。新方案保留全部点，未选中点为 `Other`。

从[完整示例](walkthrough.zh-CN.md)或[运行配置](run-pipeline.zh-CN.md)开始。PRISM 的输入是拼接图像或原始强度表。上游处理和细胞分割独立运行。

## 读出和分类

```bash
python -m prism.pipeline --config run.yaml --stage readout
python -m prism.pipeline --config run.yaml --stage calling --audit
```

第一步生成 `position.csv`、`intensity.csv` 和读出质控。第二步从通过验收的读出开始，生成分类表、颜色空间图和验收记录。直接运行不带 `--stage` 的命令也会依次完成这些步骤。`--resume` 仅复用与当前来源一致的检查点。

单独检测时可用 `python scripts/readout.py EXAMPLE --config-dir configs`。先修改 `readout.yaml` 的输出目录、文件名、检测方法和设备。单独脚本不会产生主流程的全部阶段记录。复用原始点表时使用 `readout_import`。详见[参数说明](configuration.zh-CN.md)。

PRISM30 辅助模式输出 `mapping_suggested.csv`，自动模式输出 `mapping_automatic.csv`。原 GMM 和 VIS 分别保留 `mapping_gmm.csv` 和 `mapping_postcode.csv`。按[复核流程](review.zh-CN.md)导出定稿，使用 `probe > 0` 的点做下游分析。

## 分割和表达矩阵

```bash
python scripts/segment_dapi.py EXAMPLE --base-dir /path/to/processed --method watershed --dimension 2d
```

`--nucleus-image` 默认为 `cyc_1_DAPI.tif`。`--method` 可选 watershed、stardist 或 auto。`--dimension` 可选 2d、3d 或 auto。核标签与质心输出到 `segmented/`，文件以 `_labels.tif` 和 `_centroids.csv` 结尾。3D StarDist 要求专用环境和模型。共聚焦与光片三维点检测可参考上游 AIRLOCALIZE。

将 RNA 归属到细胞后才能生成表达矩阵。历史[Notebook](../notebooks/README.zh-CN.md)展示最近核等策略，使用前先确认数据格式、坐标单位和分析依赖。

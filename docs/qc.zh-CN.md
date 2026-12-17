[English](qc.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 默认质控图

[选择码本与分层方案](codebooks.zh-CN.md) · PRISM30、31、45、46、63、64

PRISM30 默认使用[辅助复核](review.zh-CN.md)。手圈可完全跳过 GMM，自动模式可独立运行。新方案保留全部点，未选中点为 `Other`。

PRISM30 辅助或自动模式完整运行自动生成 15 张图。先看点云和人工边界，再看模型分数。`validation.json` 记录的通过状态只说明文件和技术检查通过。

## 查看顺序

以下 13 张图位于 `readout/figures/`。

| 文件 | 看什么 |
| --- | --- |
| `ColorSpace_3view.png` | 原始颜色三角形和连续层信号。A 是前三个颜色通道之和。所有 A > 0 的点都进入投影，不按分类过滤。各视图采用独立的对数计数色阶 |
| `hist_raw.png`、`hist_intensity.png` | 原始四通道和颜色强度和，包含无法投影的零分母计数 |
| `hist_chn.png`、`hist_chn_layer.png` | 用于拟合的颜色比例，按阈值分层显示的连续层信号 |
| `1-layer1.png`、`2-layer1.png`、`1-layer2.png`、`2-layer2.png` | 两层各有散点图和密度图，均为 800 × 700。在线编辑、离线导出和原图校验都要使用，不能删除 |
| `ColorSpace_gates.png`、`ColorSpace_rejected.png` | 在全部分层点云上检查门轮廓，再查门外是否整簇漏掉 |
| `gene_distribution.png`、`spatial_genes.png` | 各槽位的调用数与空间分布。每个小图独立调整亮度，强弱比较应看计数 |

检查是否把一个密集峰切成多个标签、把两个峰合并、漏掉弱簇，或在未打印位置产生大量调用。`layer_figures.yaml` 记录坐标范围、像素换算和图层。详细操作见[手圈复核](manual_gating.zh-CN.md)。

## 两份总览

`readout/readout_qc.png` 展示空间分布、原始直方图和通道相关性。直方图保留溢出计数，相关性至多使用 20 万个确定性抽样点。导入表缺少的检测步骤标为未知。

`readout/gene_calling_qc.png` 展示调用数、后验、空间分布、阈值保留情况及可用的模型诊断。没有记录的熵、目标函数或纯层点后验保持缺失。报告使用对应 JSON 绑定图像哈希。PRISM31 和 PRISM46 使用专用预处理图，PRISM46 另有纯层诊断。PRISM64 的纯层点不参与颜色三角形。VIS 有独立流程。

## 恢复

```bash
python -m prism.qc --run-dir /path/to/RUN_ID_processed --readout --gene-calling
```

可选择其中一项。这条命令从已完成的表格补做总览，不能重建分层图。缺失分层图时保留旧目录，用原始输入在新目录重跑。VIS 可以用 `python -m prism.vis_pipeline --run-id RUN_ID --config decode.yaml --qc-only` 校验已有结果并重画。

PRISM 的 `publish_density: true` 另需拼接图像和 spatial-cells。Q20 密度图使用有后验且 P > 0.99 的目标点。PRISM31 的 `calling.gmm_max_shift_fraction` 取值范围为 [0, 0.5)，可限制中心移动，启用前请用保留区域验证。

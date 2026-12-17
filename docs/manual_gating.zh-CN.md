[English](manual_gating.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 颜色空间手圈

PRISM30 默认使用[辅助复核](review.zh-CN.md)。手圈可完全跳过 GMM，自动模式可独立运行。新方案保留全部点，未选中点为 `Other`。

自动流程完成后再复核。先查看[质控图](qc.zh-CN.md)，确认层号、颜色轴和 panel。保留每层的两张原图、`layer_figures.yaml`、位置表和归档中的 `intensity_labeled.csv`。保存的门会校验原始数据、配置和图像。

## 在线复核

```bash
python -m prism.gating --config run.yaml serve --port 8765
```

在同一台电脑访问 http://127.0.0.1:8765/ 。远程访问时用 `ssh -N -L 8765:127.0.0.1:8765 operator@analysis-server` 转发端口。若通过 HTTPS 反向代理访问，应启用认证、保留 Host，并用 `--origin` 指定准确的源。不要公开未发表数据。

1. 选择 Layer 和目标，切换 Density 和 Scatter 核对簇形、邻近簇与空槽。可缩放、平移和搜索。
2. 选择 Polygon，逐个点下顶点后按 Close polygon。也可用 Lasso。蓝色覆盖和计数来自实际点集，重叠像素可能代表多个点。不同目标选中同一点时需解决冲突。
3. Adjust layers 可拖动或输入连续层阈值。Restore run split 恢复原分层。只改层也能保存 JSON，导出基因结果至少要有一个门。
4. Download gates 下载门文件，用 Reopen gates 重开。Apply and download results 下载 ZIP，其中包含独立的 `mapping_manual.csv`、门文件和来源记录。自动结果保留。

| 模式 | 导出内容 |
| --- | --- |
| Gated spots only | 旧方案只输出选中点。新方案保留所有点，未选中点为 Other |
| Trim existing calls | 对当前层涉及的目标，只保留门内原本就属于该目标的点 |
| Relabel selected spots | 用手圈标签替换选中的点，保留其余自动调用 |

人工标签没有模型后验。后两种模式要求原始自动映射未变化。

## 离线复核

```bash
python -m prism.gating --config run.yaml export --directory gate_review
```

打开 `gate_review/index.html`，或用 `python -m http.server 8766 --bind 127.0.0.1 --directory gate_review` 提供静态页面。离线模式只保存多边形，实时预览和改层请使用在线服务。将下载的文件带回原始运行环境。

```bash
python -m prism.gating --config run.yaml apply --gates prism_gates.json --output mapping_manual.csv
```

## 导入手圈 PNG

先导出离线包。保留 `manifest.js` 和所有原图，在原图副本上绘制同尺寸、无旋转的灰度 PNG，白色 255 表示选中，黑色 0 表示排除。不要裁切、缩放或使用截图。

```bash
python -m prism.gating --config run.yaml apply-masks --bundle gate_review --mask 2-layer1.png 1 mask_1.png --output mapping_masks.csv
```

`--mask` 后依次为原图文件名、panel 的 probe 编号和掩膜路径。可以重复指定。`2-layer1.png` 是第一层的密度图。不要将旧簇编号直接当作 probe 编号。只使用来源明确的掩膜，裸 PNG 无法证明原图身份。

同一目标的多个掩膜取并集，同像素的全部可见点都会选中。空选区、跨目标冲突、未知或未打印编号将被拒绝。已有文件不会被覆盖。不同来源的门要重新核验，历史桌面流程见[论文版本](https://github.com/HuangLab-PKU/PRISM-Code/tree/publication-NBT-tag)。

## 调节密度图的动态范围

选择 **Density**。新版编辑器根据可见点的原始计数重新着色。在标准的 800 × 700 图层中，每格对应 2 × 2 个像素，坐标范围不变。即使旧 PNG 的亮部已经饱和，保留的点表仍能还原峰内差异。

- 先用 **Log** 和 **Reset** 查看完整范围。少量极亮的格子压暗弱簇时，调低 **White**。如果相邻峰亮成一片，调高 **White**，留意超过白场的格数。
- 调高 **Black** 可压低弥散背景。比较强峰时可以切到 **Linear**。滑块按对数间距调节，也可以直接输入每格点数并按回车。跨层比较时请使用相同的黑白场和色阶。
- 每层的黑白场在当前会话中单独保留。调色不会改变原始 PNG、点 ID、门坐标、调用结果或导出的 JSON。**Adjust layers** 则会改变点所属的层，需单独复核。

旧离线包需要从原始运行目录重新导出才能使用这些控件。保留旧门和源文件。只有已经截断的 PNG 时，无法还原真实密度。

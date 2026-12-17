[English](README.md) · **简体中文**   |   [文档首页](docs/README.zh-CN.md)

# PRISM Code

PRISM 用来回答两个问题：组织中的每个 RNA 分子在哪里，它对应哪个基因？[论文](https://doi.org/10.1038/s41587-025-02883-7)介绍了如何把荧光颜色与强度组合成条码，在常规显微镜上只拍摄一轮，就能区分多达 64 种 RNA 靶标。

这套软件从**拼接好的图像**或**逐点原始强度和坐标**开始。如果输入图像，软件会先检测荧光点，再根据实验面板为每个点判定基因，保留原始位置和编号。你可以在浏览器里检查点云、手圈并保存边界，之后在同一批点上回放。若要进一步统计每个细胞的表达量，可以另外做细胞分割。

[快速开始](docs/quick-start.zh-CN.md) · [从图像到手圈](docs/walkthrough.zh-CN.md) · [面板与码本](docs/codebooks.zh-CN.md) · [更新记录](docs/changelog.zh-CN.md)

## 一个荧光点如何对应到一个基因？

以默认的 PRISM30 为例。红、黄、蓝三个通道的相对强度决定点在三角形里的位置。绿色通道强度与前三者之和的比值把点云分为两层，每层预期有 15 个点簇。

![绿色通道相对强度的两个峰对应两层三角图，每层各有 15 个点簇。蓝色顶点分别对应 PR9 和 PR24。](docs/assets/prism30.png)

*图中是[示例程序](examples/panel_demo.py)生成的 6,000 个合成点。同在蓝色顶点，低 G 层对应 PR9，高 G 层对应 PR24。[码本](docs/run-pipeline.zh-CN.md#发表版编号)规定这些槽位的编号，实验面板决定每个槽位对应哪个基因。*

处理真实样本时，先看两层之间有没有清晰的分界，再看圈选边界是否贴合点簇。默认的[辅助复核](docs/review.zh-CN.md)会先给出建议边界。想从空白图手圈可选 `manual`，无人值守可选 `automatic`。未分配的点保留原始坐标，标为 `Other`（`probe=0`）。

## 试跑 PRISM30

示例使用[发表版编号](docs/run-pipeline.zh-CN.md#发表版编号)。复用旧 panel 前请核对槽位。

在 Python 3.10 或更高版本的独立环境中执行。合成示例无需下载显微图像，也无需 GPU。

```bash
git clone https://github.com/HuangLab-PKU/PRISM-Code
cd PRISM-Code
python -m pip install -e .
python -m examples.prism30_demo prism_demo
python -m prism.pipeline --config prism_demo/run.yaml --run-id DEMO
```

打开 `prism_demo/DEMO_processed/readout/`。检查 `validation.json` 中的点数是否为 6,000，再看 `figures/ColorSpace_3view.png` 和各层密度图。此时 `mapping_suggested.csv` 是待复核草稿。用下面的命令启动[手圈界面](docs/manual_gating.zh-CN.md)。

```bash
python -m prism.gating --config prism_demo/run.yaml serve --port 8765
```

在浏览器中打开本机端口 8765，检查并导出圈选边界，再按[复核与导出说明](docs/review.zh-CN.md)生成 `mapping_manual.csv`。统计靶标时只计入 `probe > 0` 的点。

## 按输入选择流程

| 已有数据或目标 | 下一步 |
| --- | --- |
| 原始强度表 | 对照采集记录[映射通道并导入](docs/run-pipeline.zh-CN.md#导入原始强度表)，使用新的输出目录。 |
| 拼接图像或 OME 文件 | [安装可选依赖](docs/installation.zh-CN.md)，[配置检测](docs/run-pipeline.zh-CN.md#从拼接图像开始)。 |
| 已有分类结果 | [检查质控图](docs/qc.zh-CN.md)，[在浏览器中手圈](docs/manual_gating.zh-CN.md)。 |
| 未拼接的视野 | 先通过上游工具生成[支持的布局](docs/data-architecture.zh-CN.md)。 |
| 论文复现 | 使用[论文版本](https://github.com/HuangLab-PKU/PRISM-Code/tree/publication-NBT-tag)和配套说明。 |

## 仓库导航

- 运行与复核：[配置](docs/run-pipeline.zh-CN.md)、[手圈与掩膜导入](docs/manual_gating.zh-CN.md)、[输出目录](docs/output_layout.zh-CN.md)。
- 单独处理：[配置文件](configs/)、[脚本](scripts/README.zh-CN.md)、[Notebook](notebooks/README.zh-CN.md)。
- 开发：[Python 包](prism/)、[合成示例](examples/prism30_demo.py)、[测试](tests/)。
- 历史版本：[归档脚本](archive/README.zh-CN.md)。包内保留 `legacy/` 模块供旧代码导入。

## 数据来源

[小鼠胚胎](https://zenodo.org/records/13219763) · [肝癌](https://zenodo.org/records/13208941) · [小鼠脑三维数据](https://zenodo.org/records/12673246) · [细胞分型与分析](https://zenodo.org/records/12755414) · [肝癌二维未拼接图像](https://disk.pku.edu.cn/link/AA83FADBB90EB14BAE8E9DE5889E94AFF9)

其他资源包括[探针设计](https://github.com/tangmc0210/probe_designer)、[StarDist](https://github.com/stardist/stardist) 和 [AIRLOCALIZE](https://github.com/timotheelionnet/AIRLOCALIZE)。申请上游 `spatial_img_core`、更多数据或技术支持，请联系 huanglab111@gmail.com。

## PRISM · Nature Biotechnology

Chang et al. [High-plex spatial RNA imaging in one round with conventional microscopes using color-intensity barcodes](https://doi.org/10.1038/s41587-025-02883-7) · [bioRxiv](https://doi.org/10.1101/2024.06.29.601330)

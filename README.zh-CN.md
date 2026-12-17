[English](README.md) · **简体中文**   |   [文档首页](docs/README.zh-CN.md)

# PRISM Code

[选择码本与分层方案](docs/codebooks.zh-CN.md) · PRISM30、31、45、46、63、64

PRISM30 默认使用[辅助复核](docs/review.zh-CN.md)。手圈可完全跳过 GMM，自动模式可独立运行。新方案保留全部点，未选中点为 `Other`。

PRISM 通过单轮成像中的颜色与强度组合识别 RNA。输入拼接图像或逐点原始强度表，输出每个点的基因判定、颜色空间图和质控报告。DAPI 分割可单独运行。

[正式论文](https://doi.org/10.1038/s41587-025-02883-7) · [预印本](https://doi.org/10.1101/2024.06.29.601330) · [使用文档](docs/README.zh-CN.md) · [更新记录](docs/changelog.zh-CN.md)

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

在 `prism_demo/DEMO_processed/readout/` 下查看 `mapping_suggested.csv` 和 `validation.json`。先打开 `figures/ColorSpace_3view.png` 看原始点云，再逐层比较散点图和密度图。[快速开始](docs/quick-start.zh-CN.md)列出了验收标准。

[从图像到手圈的完整示例](docs/walkthrough.zh-CN.md)覆盖检测、手圈、掩膜回放和分割。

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

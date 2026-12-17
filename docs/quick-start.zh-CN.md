[English](quick-start.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 快速开始

PRISM30 默认使用[辅助复核](review.zh-CN.md)。手圈可完全跳过 GMM，自动模式可独立运行。新方案保留全部点，未选中点为 `Other`。

在 PRISM-Code 根目录和独立的 Python 3.10+ 环境中运行。首次使用可先看[安装说明](installation.zh-CN.md)。

## 运行 PRISM30 合成示例

```bash
python -m pip install -e .
python -m examples.prism30_demo prism_demo
python -m prism.pipeline --config prism_demo/run.yaml --run-id DEMO
```

[示例生成器](../examples/prism30_demo.py)要求使用新目录。它生成 6,000 个点，30 个槽位各 200 个，同时写入位置表、强度表、panel、码本、采集配置和 `run.yaml`。它从强度表开始，不测试图像检测或真实样本的特异性。重新生成时请同时修改两条命令中的目录名。

## 核对结果

进入 `prism_demo/DEMO_processed/`。

| 文件 | 应看到的内容 |
| --- | --- |
| `readout/validation.json` | 6,000 个输入点、30 个已打印槽位、完整质控图清单 |
| `readout/mapping_suggested.csv` | 每个输入点一行，按 `index` 关联坐标。复核 `call_source` 和建议门 |
| `readout/figures/` | 13 张 PNG，包括四张 800 × 700 手圈图和坐标元数据 `layer_figures.yaml` |
| `readout/readout_qc.png`、`readout/gene_calling_qc.png` | 两张[总览图](qc.zh-CN.md)及对应 JSON |
| `logs/prism30/gene_counts.csv` | 30 个槽位的调用数 |

先看 `ColorSpace_3view.png` 原始点云，再比较每层 `1-layerK.png` 与 `2-layerK.png`。需要逐点复核时运行 `python -m prism.gating --config prism_demo/run.yaml serve --port 8765`，然后参考[手圈说明](manual_gating.zh-CN.md)。若要额外回读全表核查，在首次运行时加 `--audit`。

## 替换为真实数据

核对[运行方案](run-pipeline.zh-CN.md)、[采集信息](acquisition-profile.zh-CN.md)和完整 panel。已有原始点表时填写 `readout_import`。从拼接图像开始时改用 `readout_config_dir` 并安装所需依赖。使用新的输出目录，保留源文件。[发表数据](../README.zh-CN.md#数据来源)可能需要转换历史列名。分割与细胞分析见[分阶段使用](detailed-usage.zh-CN.md)。

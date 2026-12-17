[English](README.md) · **简体中文**   |   [文档首页](../docs/README.zh-CN.md)

# 单独运行的脚本

新运行优先查看[主流程](../docs/run-pipeline.zh-CN.md)。下列命令在仓库根目录执行。

| 命令 | 用途 |
| --- | --- |
| `python scripts/readout.py EXAMPLE --config-dir configs` | 按 `readout.yaml` 独立检测与读出 |
| `python scripts/gene_calling.py --config run.yaml` | 已有主流程读出记录时单独分类，相当于 `--stage calling` |
| `python scripts/segment_dapi.py EXAMPLE --base-dir /path/to/processed` | DAPI 分割 |
| `python scripts/calibrate_channels.py --help` | 为通用分类器估算校正矩阵 |

另见[手圈复核](../docs/manual_gating.zh-CN.md)和[历史脚本](../archive/README.zh-CN.md)。

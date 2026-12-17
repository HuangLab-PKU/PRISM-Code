[English](configuration.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 参数说明

先确定运行入口。`python -m prism.pipeline` 使用[运行配置](run-pipeline.zh-CN.md)，通用 Python 分类器使用 `gene_calling*.yaml`。两套参数分开读取。

## 检测和读出

以仓库内的 [readout.yaml](../configs/readout.yaml) 为模板。

| 参数 | 如何设置 |
| --- | --- |
| `base_dir` | 与 `run.yaml` 相同的绝对输出根目录 |
| `channels` | `file` 对应拼接通道文件，`name` 指定标准 `chnNN`。例如 `cyc_1_TxRed.tif` 可以映射为 `chn01`，前提是光路一致 |
| `detection_method` | 可选 `spotiflow`、`gaussian_tophat`、`tophat` |
| `detection_prob_thresh`、`device` | Spotiflow 概率阈值和设备，留空时分别使用模型默认值和自动选择 |
| `detection_snr` | 传统方法的逐通道信噪比，键与 `name` 一致 |
| `tophat_radius`、`search_radius` | 背景滤波半径和局部找峰半径，以像素计。半径 1 对应 3 × 3 窗口 |
| `dedup_threshold` | 跨通道去重距离，单位为像素 |
| `block_size`、`block_overlap`、`n_workers` | 分块尺寸、重叠区与进程数。内存紧张时先减小分块或进程数 |

## 通用分类器

[主配置](../configs/gene_calling.yaml)通过 `config_modules` 组合[基础参数](../configs/generic/gene_calling_base.yaml)和 [GMM 参数](../configs/generic/gene_calling_gmm.yaml)，再应用 `overrides`。预设位于 `configs/generic/gene_calling_full.yaml` 和 `configs/generic/gene_calling_spherical.yaml`。

```python
from prism.gene_calling.pipeline import SignalClassificationPipeline
pipeline = SignalClassificationPipeline(config_path="configs/gene_calling.yaml")
```

- `channel_correction` 声明通道顺序和 4 × 4 变换矩阵。单位矩阵不校正串色。用 `scripts/calibrate_channels.py` 根据校准样本估算矩阵。
- `codebook` 指定码表，`prism_panel` 描述面板。核对通道名、等级和目标编号。PRISM30 可从[随仓码本](../configs/codebooks/prism30.csv)开始。
- `classification` 选择 GMM 或码本 GMM。常见参数包括 `covariance_type`、`max_iter`、`tol`、`random_state` 和初始化次数。PoSTcode 依赖单独安装，见[安装说明](installation.zh-CN.md)。

## 细胞分割

`python scripts/segment_dapi.py EXAMPLE --base-dir /path/to/processed` 通过命令行接收核通道、维度和方法。高级参数见 `prism/cell_segmentation/segmentation_config.py`。先在小区域核对检测与分割，再运行完整切片。

[English](data-architecture.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 数据布局

## 原始图像与拼接

显微镜输出的视野和 Z 层可能使用 `C001-T0001-cy3-Z000.tif` 等命名。焦面合成、照明校正、配准和拼接由上游处理。`focal_stacked/`、`background_corrected/`、`resized/`、`registered/` 属于上游目录。PRISM 直接使用拼接结果或原始点表。

## 拼接图像

每次采集使用独立的 `<RUN_ID>_processed/stitched/`。常见输入如下。

| 布局 | 说明 |
| --- | --- |
| `mosaic.ome.tif` | 已完成的多通道金字塔 OME-TIFF。可恢复的主流程优先使用此布局 |
| `mosaic.ome.zarr/` | 底层读取器支持。使用可恢复流程前先完成 OME-TIFF 输出 |
| `cyc_1_cy5.tif`、`cyc_1_TxRed.tif`、`cyc_1_cy3.tif`、`cyc_1_FAM.tif`、`cyc_1_DAPI.tif` | 旧版逐通道 TIFF，使用未压缩文件以便内存映射 |

OME 读取需安装 `mosaic`。即使使用多通道 OME，`readout.yaml` 也用 `cyc_<cycle>_<channel>.tif` 选择对应平面。已有点表时可跳过图像输入，见[运行配置](run-pipeline.zh-CN.md)。

## 表格与关联

`position.csv` 包含唯一整数 `index` 和坐标 `Y,X`。`intensity.csv` 包含同序的 `index` 和每个通道的原始强度。两表不能只取交集。输出的 `mapping_gmm.csv` 可少于输入点数，应按 ID 关联。DAPI 分割需要核图像。基因表达矩阵还需要将 RNA 点关联到细胞或细胞核。

保留原始数据、配置和输出记录，预留拼接及中间表空间。目录分工见[输出目录](output_layout.zh-CN.md)。

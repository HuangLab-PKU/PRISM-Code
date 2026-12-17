[English](changelog.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 更新记录

## 未发布

- 通用评估器按面板分层。总览图可以抽样，手圈图保留各层全部点。联合 GMM 按标签分组显示，纯 G 槽单独处理。
- 修复 Q20 筛选后无点时靶标名中的斜杠导致密度图导出失败的问题。Windows 安装要求 `threadpoolctl>=3.8.0`。

- 提供[六种发表版编号的等级表](codebooks.zh-CN.md)和配套复核流程。三层方案使用两个独立拒识带，纯 G 槽单独处理。
- 保留分层分数在 CSV 回读时的精度。PR31 和 PR46 的原有专用流程保持不变，提供码本时会校验其编号。

- **PRISM30 编号更正。** 随仓码本改用[发表版编号](run-pipeline.zh-CN.md#发表版编号)，PR6–15 和 PR21–30 的颜色等级组合发生变化。复跑旧结果时保留原 panel 和码本。可选的 PoSTcode 比例表生成器改为按层分组，输出与读取器一致的通道名。

- 在线和离线编辑器新增[密度图动态范围](manual_gating.zh-CN.md#调节密度图的动态范围)。旧离线包需重新导出。
- 增加[历史手圈对照](run-pipeline.zh-CN.md#对照历史手圈结果)，核对点 ID、码本顺序与颜色坐标。

- 默认示例和省略 `profile` 的运行使用 PRISM30。使用显式码本，保留其他方案的独立入口。增加[拼接图像到手圈的完整示例](walkthrough.zh-CN.md)。
- 默认完整运行生成 13 张分项图和两份质控总览。阶段记录覆盖相应图片，恢复时核验产物。
- 英文和简体中文文档可按页切换。通用分类器的模块与预设移至 `configs/generic/`，仍使用 `configs/gene_calling.yaml` 作为原入口。
- 旧桌面 PNG 可对照离线包导入。浏览器支持手圈、实时预览、层阈值调整和独立导出。旧脚本移至[归档](../archive/README.zh-CN.md)。
- 统一配置、原始强度映射、校准记录和阶段恢复。增加 OME-TIFF、OME-Zarr 支持，规范通道命名，缺失输入时拒绝产生误导性结果。
- 读出与分类总览自动生成。提供 PRISM31、PRISM46、显式码本方案及可选 VIS 流程。历史整合证据见[流程整合记录](pipeline_refactor.zh-CN.md)。

## 早期版本

2024 年 12 月的 1.0.0 将流程拆为模块并引入 YAML 配置。2024 年 11 月的 0.9.0 是初始实现。复现论文时优先查看[论文标签](https://github.com/HuangLab-PKU/PRISM-Code/tree/publication-NBT-tag)。

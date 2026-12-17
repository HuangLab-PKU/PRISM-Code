[English](README.md) · **简体中文**

# PRISM 使用文档

[选择码本与分层方案](codebooks.zh-CN.md) · PRISM30、31、45、46、63、64

PRISM30 默认使用[辅助复核](review.zh-CN.md)。手圈可完全跳过 GMM，自动模式可独立运行。新方案保留全部点，未选中点为 `Other`。

[完整实操示例](walkthrough.zh-CN.md)覆盖拼接图像读出、质控、在线手圈、离线回放和分割。

第一次运行建议先[安装软件](installation.zh-CN.md)，再用 [PRISM30 合成示例](quick-start.zh-CN.md)核对输出。已有数据时可直接查看[运行配置](run-pipeline.zh-CN.md)。

| 任务 | 入口 |
| --- | --- |
| 确定通道、光路和校准 | [采集配置](acquisition-profile.zh-CN.md) |
| 准备拼接图像或点表 | [数据布局](data-architecture.zh-CN.md) |
| 查找分类结果、计数和检查点 | [输出目录](output_layout.zh-CN.md) |
| 检查原始点云与自动分类 | [质控图](qc.zh-CN.md) |
| 手圈、调整分层或导入掩膜 | [手圈复核](manual_gating.zh-CN.md) |
| 单独运行检测、分类或分割 | [分阶段使用](detailed-usage.zh-CN.md) |
| 配置检测与通用分类器 | [参数说明](configuration.zh-CN.md) |

更多入口包括[脚本索引](../scripts/README.zh-CN.md)、[Notebook](../notebooks/README.zh-CN.md)、[历史归档](../archive/README.zh-CN.md)、[更新记录](changelog.zh-CN.md)和[流程整合记录](pipeline_refactor.zh-CN.md)。[项目首页](../README.zh-CN.md)提供论文、数据和联系方式。

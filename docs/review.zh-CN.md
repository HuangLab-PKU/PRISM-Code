[English](review.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# PRISM 手圈与辅助分类

[选择码本与分层方案](codebooks.zh-CN.md) · PRISM30、31、45、46、63、64

先按[完整示例](walkthrough.zh-CN.md)生成图像，或[导入原始点表](run-pipeline.zh-CN.md)。下文的两层示例使用默认方案  `prism30_review_v1`。显式指定 `prism30_codebook_v1` 时仍使用原来的四通道联合拟合和输出。复跑旧实验时保留原代码版本、码本和原始输入。不同 panel 需选择对应的复核方案。VIS 有独立流程。

## 在 run.yaml 中选择模式

| `mode` | 读出之后 | `validation.json` 状态 |
| --- | --- | --- |
| `manual` | 只准备未分类的分层点云，跳过 GMM，等待手圈或导入门 | `AWAITING_GATES` |
| `assisted`（默认） | 根据密度或已复核模板生成建议门，输出 `mapping_suggested.csv` | `AWAITING_REVIEW` |
| `automatic` | 无人值守拟合并应用密度门，输出 `mapping_automatic.csv` | `AUTOMATIC_COMPLETE` |

程序不会自动打开浏览器。只有新的复核方案接受上述选项。如果旧配置省略了 `profile`，复现时请明确写出旧方案，变更参数后使用新目录。

```yaml
profile: prism30_review_v1
mode: assisted
calling:
  gains: [1, 1, 1, 1]
  blue_from_g: 0
  min_total: 0
  layer_band: [0.10, 0.15]
  min_spots: 20
  posterior: 0.8
  density_fraction: 0.025
```

将这些参数写入[完整输入配置](run-pipeline.zh-CN.md#导入原始强度表)。默认值适用于合成示例。实际采集要核对光路、码本四列等级和发表版编号。始终传入原始强度，采集校准 ID 描述输入条件。

## 先看分层点云

三层设计或带纯 G 槽的设计请同时查看[分层规则](codebooks.zh-CN.md)。

1. B 通道先减去 `blue_from_g × G`，负值截为零。按 Ye、B、R、G 的顺序乘以各通道增益。A 表示校正后三个颜色通道的和。
2. 保留 A > 0、A + G ≥ `min_total` 的点。设置了 `max_colour` 时还要求 A ≤ 该值。检查原始点云和校正后的直方图。调整层阈值不会恢复被强度条件排除的点。
3. G/A 小于等于下界时进入低层，大于等于上界时进入高层，中间开区间暂不分类。先确定坐标和层，再拟合。在线调整阈值能让中间带的点重新进入图层，不会重写原表。
4. 打开 `review.json` 和[质控图](qc.zh-CN.md)。分层散点图与密度图使用该层全部通过强度条件的点。对照设计检查弱峰、顶点、簇的拆分和空槽。不能只看后验。

开发时复核 E13.5 存档点表使用了 `blue_from_g: 0.25`、`gains: [1, 1, 1, 2.5]`、`min_total: 500`、`max_colour: 20000` 和 `layer_band: [0.10, 0.20]`。它们是该点表的复现条件，不能直接用于其他批次。门边界上的浮点运算可能造成旧数值规则与多边形结果的差异。

## 复核和定稿

```bash
python -m prism.pipeline --config run.yaml --audit
python -m prism.gating --config run.yaml serve --port 8765
```

在同一台电脑打开 http://127.0.0.1:8765/ 。**Density range** 只调显示。**Adjust layers** 的橙色区域为拒识带，改完后需重新检查所有层。**Flagged targets only** 只筛选初始诊断标出的目标，其他门也要核对。点击已有门拖动顶点，或删除重画。**Start blank** 清空草稿重新手圈，**Restore suggestions** 恢复初始建议。证据不足时允许没有建议门，未打印位置不能圈为目标。

用 **Download gates** 保存复核后的 JSON，然后执行以下命令。

```bash
python -m prism.gating --config run.yaml finalize --gates prism_gates.json --directory reviewed
```

新目录中包含门文件、`mapping_manual.csv`、计数表、质控图、空间分布和独立的 `validation.json`。检查完成记录后再用结果，源运行保持不变。只需 CSV 时可用 [apply 或 apply-masks](manual_gating.zh-CN.md)。新方案保留每个原始点。`probe=0`、`Gene=Other` 表示没有分配目标。`call_source` 中的 `intensity`、`layer_gap` 和 `outside_gates` 分别表示强度筛除、层间带和门外。下游分析筛选 `probe > 0`。多边形没有模型后验，不支持按 Q20 交付密度图。

## 跨切片复用

```bash
python -m prism.gating --config run.yaml template --gates prism_gates.json --output reference.json
```

在下一张切片的配置中填写 `mode: assisted` 和 `template: reference.json`。路径相对新配置文件。panel、码本、采集文件哈希及校准和分层参数须匹配。人工改过的层阈值会随模板保留。普通门文件只能用于原始来源。

程序用原门内部的点估计中位数平移和两个方向的缩放，缩放幅度最多 20%。点数不足、宽度异常、越界或跨目标冲突会触发复核。移动超过 0.075 个颜色坐标单位的门需重画。检查 `gate_diagnostics.json` 和相邻峰，不能直接把迁移结果视为定稿。

## 建议门如何生成

每层独立拟合带码本锚点的各向同性高斯混合模型，可重复抽取最多 50,000 个点，中心移动不超过最近邻间距的 42%。全层数据用于估计密度。按照后验、距离和局部对比度筛选网格，在支持充分的峰周围生成连通轮廓。弱峰、空心轮廓、歧义和冲突可以不出门。最终选点使用连续坐标。`posterior` 是生成候选区域的条件，不是单点置信度。

在不同切片上分别检查手圈找回率和 `Other` 错收率。自动模式用于初筛。生物学复核仍应以点云和人工门为准。

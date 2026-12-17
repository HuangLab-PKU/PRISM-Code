[English](codebooks.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# PRISM 码本

先核对实际设计，再填写目标。panel 必须包含全部设计槽位，包括未打印对照。三层各 15 个颜色码、没有纯 G 槽时选 PRISM45。如果设计包含独立的第 46 槽，只是这批没有打印它，仍应使用 PRISM46 并把第 46 行标为 `unprinted`。不要根据文件名或检出的基因数推断规格。

| 码本 | 复核方案 | 颜色网格 | 纯 G 槽 | 采集校准 ID |
| --- | --- | --- | --- | --- |
| [PRISM30](../configs/codebooks/prism30.csv) | `prism30_review_v1`（默认） | 2 × 15 | 无 | `prism30_raw_identity_v1` |
| [PRISM31](../configs/codebooks/prism31.csv) | `prism31_review_v1` | 2 × 15 | PR31 | `prism31_run_calibrated_v1` |
| [PRISM45](../configs/codebooks/prism45.csv) | `prism45_review_v1` | 3 × 15 | 无 | `prism45_raw_identity_v1` |
| [PRISM46](../configs/codebooks/prism46.csv) | `prism46_review_v1` | 3 × 15 | PR46 | `prism46_run_calibrated_v1` |
| [PRISM63](../configs/codebooks/prism63.csv) | `prism63_review_v1` | 3 × 21 | 无 | `prism63_raw_identity_v1` |
| [PRISM64](../configs/codebooks/prism64.csv) | `prism64_review_v1` | 3 × 21 | PR64 | `prism64_run_calibrated_v1` |

码本只记录光学等级。`gene` 是补零的槽位 ID，例如 `PRISM_09`。真实目标写在 `panel.csv`。文件列顺序是 R、Ye、G、B，即 `chn03,chn01,chn04,chn02`，请按列名匹配。标准颜色轴 Ye、B、R 的等级之和在 15 码网格上为 4，在 21 码网格上为 5。

## 核对三角形编号

每一层都使用[发表版本的重排顺序](https://github.com/HuangLab-PKU/PRISM-Code/blob/publication-NBT-tag/src/gene_calling/legacy/gene_calling_GMM.py#L152-L160)。复用手圈前先核对顶点。

| 按 R / Ye / B 排列的顶点 | 低层 | 中层（仅三层方案） | 高层 |
| --- | --- | --- | --- |
| 30 / 31 | 1 / 5 / 9 | — | 16 / 20 / 24 |
| 45 / 46 | 1 / 5 / 9 | 16 / 20 / 24 | 31 / 35 / 39 |
| 63 / 64 | 1 / 6 / 11 | 22 / 27 / 32 | 43 / 48 / 53 |

21 码网格内部六个位置有特定顺序，直接套用通用螺旋会换错编号。纯 G 槽按 R、Ye、G、B 记录，PR31 为 `(0,0,1,0)`，PR46 和 PR64 为 `(0,0,2,0)`。它们不在颜色三角形上。

## 试跑合成示例

```bash
python -m examples.panel_demo practice45 --size 45
python -m prism.pipeline --config practice45/run.yaml --run-id DEMO --audit
python -m prism.gating --config practice45/run.yaml serve --port 8765
```

打开 http://127.0.0.1:8765/ 切换三层，每层应看到 15 个目标和 3,000 个点。改用其他规格时更换 `--size` 和输出目录。只生成等级表可执行 `python -m prism.codebooks 45 new/prism45.csv`。生成器拒绝覆盖现有文件。

## 配置真实数据

结合[运行配置](run-pipeline.zh-CN.md)、[采集参数](acquisition-profile.zh-CN.md)和[复核模式](review.zh-CN.md)操作。输入、校准、码本、panel 必须配套。合成示例的阈值不能未经复核直接用于实验。

- 两层使用两个边界。**三层必须在 `calling.layer_band` 填写四个严格递增的边界**。设为 `[a,b,c,d]` 时，低层 ≤ a，中层包含 b 到 c 两端，高层 ≥ d。两个开区间暂不分类。界面显示四个控件和两条橙色拒识带。三层辅助或自动模式完整运行生成六张分层图，共 17 张质控图。
- 默认分层分数为蓝通道扣除、增益调整后的 G/A。若光学条件已有校准，`g_ye_factor` 会让分数乘以 exp(系数 × Ye/A)，`b_g_factor` 再让 B 乘以 exp(系数 × 校正后分数)，最后重新归一化颜色。两者默认均为 0。边界按此分数填写，不能直接使用历史对数变换后的阈值。
- 带纯 G 槽的复核方案使用 v2 采集配置，必须提供正的 `calibration.pure_layer_min` 和 `calibration.pure_layer_ratio`。按标准通道顺序排列的实测满秩 4 × 4 `calibration.unmixing` 对 PRISM64 必填，对 PRISM31/46 可选。先用解混后的信号判定纯 G，再处理颜色网格。G 需达到最小值且严格大于比例阈值乘颜色和。避免重复校正。
- 手圈模式也会按纯 G 规则单独处理这些点。已打印目标记作 `pure_layer`，未打印则记作 `Other` 和 `pure_unprinted`，均无模型后验。可在 `review.json` 查看数量。门模板要求相同设计和校准。
- `prism31_legacy_v1` 和 `prism46_v1` 仍使用原有光学流程和固定编号。若提供码本，顺序必须一致。`prism64_codebook_v1` 仍使用联合拟合。码本验证不代表完成真实光路验证。

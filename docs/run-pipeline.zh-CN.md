[English](run-pipeline.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 运行 PRISM

[选择码本与分层方案](codebooks.zh-CN.md) · PRISM30、31、45、46、63、64

PRISM30 默认使用[辅助复核](review.zh-CN.md)。手圈可完全跳过 GMM，自动模式可独立运行。新方案保留全部点，未选中点为 `Other`。

## 发表版编号

[默认 PRISM30 码本](../configs/codebooks/prism30.csv)按[论文版本中的重排函数](https://github.com/HuangLab-PKU/PRISM-Code/blob/publication-NBT-tag/scripts/gene_calling_1_preprocess.py#L206-L232)编号。每层从红色顶点出发，先沿三角形外圈排列，最后是内部三个颜色码。

| 颜色位置 | 低 G 层 | 高 G 层 |
| --- | --- | --- |
| R | PR1 | PR16 |
| Ye | PR5 | PR20 |
| B | PR9 | PR24 |
| 内部三点 | PR13–15 | PR28–30 |

**历史运行**使用的[旧版逐行码本](../configs/codebooks/legacy/prism30_rowwise.csv)把蓝色顶点编号为 PR15 和 PR30。恢复旧任务时保留原码本、panel 和代码版本。重新分析时，先用四个通道的等级匹配物理位置，再对齐 panel，使用新目录运行。不要按行号直接改旧结果，初始化顺序变化也可能改变拟合结果。

自定义码本仍按显式设计处理。可选的 PoSTcode 比例表在相同的 30 个编号后另加 `Pure_Cy3` 类别。PRISM30 颜色网格本身没有纯层槽位。更正编号不会自动恢复历史光学校正、分层阈值或 `Other` 拒识规则。

在仓库根目录运行 `python -m prism.pipeline --config run.yaml`。示例和未填写 `profile` 的配置默认选择 PRISM30。建议将方案明确写进可复现的配置。程序不会根据文件名推断 panel。

| profile | 设计与用途 | calibration_id |
| --- | --- | --- |
| `prism30_review_v1` | 默认，先分层再手圈或建议门 | `prism30_raw_identity_v1` |
| `prism31_review_v1` | 2 × 15 + 纯 G | `prism31_run_calibrated_v1` |
| `prism45_review_v1` | 3 × 15 | `prism45_raw_identity_v1` |
| `prism46_review_v1` | 3 × 15 + 纯 G | `prism46_run_calibrated_v1` |
| `prism63_review_v1` | 3 × 21 | `prism63_raw_identity_v1` |
| `prism64_review_v1` | 3 × 21 + 纯 G | `prism64_run_calibrated_v1` |
| `prism30_codebook_v1` | 兼容旧版联合拟合 | `prism30_raw_identity_v1` |
| `prism31_legacy_v1` | 30 个颜色码和独立纯层槽位 | `prism31_legacy_optics_v1` |
| `prism46_v1` | 45 个颜色码和独立纯层槽位 | `prism46_exp20_optics_v1` |
| `prism64_codebook_v1` | 3 × 21 个颜色码和独立纯层槽位，要求实测校准 | `prism64_run_calibrated_v1` |
| `vis31_5bit_single_acquisition_v1` | 单次采集的五通道二进制读出，使用 PoSTcode | 独立 VIS 配置 |

PRISM64 有合成测试，仍需按真实采集条件验证。VIS 从已保存的五通道点表开始，使用独立的数值配置。

## 导入原始强度表

下面的文件名和列名仅作示例。相对路径以 `run.yaml` 所在目录为基准。请先复制[PRISM30 码本](../configs/codebooks/prism30.csv)到该目录并核对实际设计。

```yaml
schema: prism_run_v2
profile: prism30_review_v1
mode: assisted
run_id: EXAMPLE
base_dir: ./replay
panel: panel.csv
codebook: prism30.csv
acquisition_profile: instrument_channels.yaml
readout_import:
  intensity: original/intensity.csv
  positions: original/position.csv
  intensity_state: raw
  index_column: index
  channels:
    chn01: r01_ex586
    chn02: r01_ex485
    chn03: r01_ex628
    chn04: r01_ex531
```

- `channels` 左侧为标准通道，右侧为原始列名。只有采集映射确实相符时才能照用。原表已经含 `Y` 和 `X` 时可省略 `positions`。两张表必须有完全同序、唯一的整数 ID。无名索引可声明为 `index_column: 'Unnamed: 0'`。
- `panel.csv` 必须恰好包含 `probe,gene,class` 三列，每个槽位一行。类别为 `RNA`、`protein` 或 `unprinted`。未打印槽位用 `-` 占位。码本使用 `PRISM_01` 起的顺序编号和四列标准通道等级，实际基因名称写在 panel 中。
- [采集配置](acquisition-profile.zh-CN.md)必须与方案匹配。PRISM30 和 PRISM64 都要求码本，不能使用 PRISM31/46 的 `calling` 调参项。使用新的 `base_dir` 保留原结果。

## 从拼接图像开始

1. 将[拼接结果](data-architecture.zh-CN.md)放到 `BASE/EXAMPLE_processed/stitched/`。读取 OME 并使用 Spotiflow 时安装 `python -m pip install -e ".[mosaic,spotiflow]"`，确认设备与模型可用。
2. 将 [readout.yaml](../configs/readout.yaml) 复制到 `run.yaml` 旁。两个配置填写相同的绝对 `base_dir`。把整个 `readout_import` 替换为 `readout_config_dir: .`，保留 panel、码本和采集配置。
3. 核对每个文件对应的 `chnNN` 及 `detection_snr`。在采集配置中声明所有输出通道。复现旧结果时保留检测器、模型和阈值。阈值留空会使用模型默认值。
4. 运行页首命令即可完成检测和分类。不要预先在同一目录单独运行读出脚本。

使用本地 Spotiflow 权重时，将 `readout.yaml` 的 `detection_model_path` 指向完整模型目录。如果 `run.yaml` 还声明了 `detector_model_dir`，两个路径分别相对于各自的配置文件解析，必须指向同一目录。显式指定的模型缺失时，先补齐权重再重跑。

## 复跑旧版 PRISM31 和 PRISM46

先核对原始配置。`prism31_legacy_v1` 使用两层各 15 个颜色槽，默认 `sg=3`、`pure_g_ratio=1`。`prism46_v1` 使用三层各 15 个颜色槽和独立的光学校准。两者的最后一槽分别为纯 G 的 PR31 和 PR46。即使该槽没有印制，也要保留并标为 `unprinted`。直接从原配置启动 `python -m prism.pipeline --config run.yaml`，保留原校准和阈值。改用[复核流程](review.zh-CN.md)时，请另建输出目录。

## 恢复与核对

`--stage readout` 只做检测或导入。该阶段通过后可用 `--stage calling` 接续。`--resume` 要求代码、配置、输入和产物与记录一致。`--audit` 会增加全表回读与来源比对。历史结果建议用原版本恢复，或把原始点表导入新目录。不要重用旧检查点或将已转换的强度当作原始输入。

仅有后验概率的旧方案可用 `publish_density: true`， 需要 spatial-cells 和拼接图像。另见[目录](output_layout.zh-CN.md)、[质控](qc.zh-CN.md)和[手圈](manual_gating.zh-CN.md)。

## 对照历史手圈结果

复核发表数据时，先找到当年手圈使用的原始点表。重新检测会改变点的位置和数量。如果第一列没有表头，其他列为 `Y,X,R,Ye,B,G`，并且采集记录确认轴顺序相同，可以将上面的导入段换为以下配置。

```yaml
readout_import:
  intensity: original/raw_spot_intensity_value.csv
  intensity_state: raw
  index_column: "Unnamed: 0"
  channels: {chn01: Ye, chn02: B, chn03: R, chn04: G}
```

1. 优先用原始整数 ID 关联，再逐点核对 X、Y。同一位置可能有多个检测点。缺少稳定 ID 时应单列无法唯一匹配的点，不能直接按坐标保留第一条。
2. 逐个核对槽位与四通道等级，尤其要检查层号。按行排列和沿三角形外圈排列的两份码本可能都有 30 行，开头几个槽位也可能相同，后面却完全不同。保留独立的原设计码本。
3. 核对背景扣除、通道串色、增益、颜色分母、筛选和分层规则。默认不校正，请按原实验设置参数。历史图可能做过蓝通道校正和 G 增益调整。若旧规则用两个阈值排除中间带，一个切点无法复现它。不得把变换后的数据声明成原始强度。
4. 在同一批点上比较，单列未进入参考表的点、手圈点中找回相同目标的比例，以及 `Other` 中被分配给任意目标的比例。模型高后验不能代替人工拒识。先检查[密度图](manual_gating.zh-CN.md)，再判断是否需要重圈。

门文件绑定原始运行。严格回放需要当年的坐标变换和分层。若只保留了旧标签表，就把它作为对照，在当前点云上另画新门。不要修改来源哈希。

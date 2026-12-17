[English](acquisition-profile.md) · **简体中文**   |   [文档首页](README.zh-CN.md)

# 光路与通道身份

`chnNN` 是一次运行内的稳定通道标识。PRISM 的 `chn01`、`chn02`、`chn03` 按顺序组成颜色轴，三者之和为 A。`chn04` 为层轴，同样以 A 为分母。轴顺序决定投影方向、码本位置和门的坐标，不能按波长自动重排。额外采集通道可以记录而不参与解码。

为仪器和探针组合建立可复用的 YAML，用 `acquisition_profile` 引用。下面只展开一个通道。**必须补齐全部解码和输出通道**。完整的合成文件可通过[示例](quick-start.zh-CN.md)生成。

```yaml
schema: prism_acquisition_v1
id: instrument_and_probe_set_v1
instrument:
  model: replace_with_measured_setup
  detector: replace_with_detector
optical_setup: recorded_filter_set_revision
calibration_id: prism30_raw_identity_v1
channels:
  chn01:
    fluorophore: replace_with_fluorophore
    light_source:
      type: replace_with_source
      excitation_nm: null
    filters:
      excitation: null
      dichroic: null
      emission: null
    display_rgb: null
```

历史光学信息缺失时显式标为 `unknown` 或 `null`。`display_rgb` 是显示用的 sRGB 三元组，可通过 `display_rgb_source` 记录来源。单色强度不能直接还原真实颜色。未指定显示颜色时，`prism.acquisition.colorize_plane` 会拒绝着色。

更换染料或光路后要重新确认通道映射和校准。PRISM64 还要求按通道 ID 排列的 `calibration.unmixing` 和实测 `pure_layer_min`、`pure_layer_ratio`。纯层点单独处理，没有后验概率。v2 将采集配置快照、轴和 SHA-256 保存到 `readout/channel_manifest.json`。

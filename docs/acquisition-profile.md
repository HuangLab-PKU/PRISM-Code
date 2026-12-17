**English** · [简体中文](acquisition-profile.zh-CN.md)   |   [Documentation](README.md)

# Acquisition profiles and channel identity

Use `chnNN` as the channel identity within a run. This identifier keys a record with the fluorophore, instrument, light source, optical train, detector and optional display colour. The PRISM design declares an ordered list of colour axes and a layer axis. The first three axes of the current PRISM designs form the triangle after division by their intensity sum. The layer axis uses the same denominator. The order matters for projection, codebook and gates. Numerical calibration also binds directional channel corrections.

Use design order for the initial assignment. Persist the assignments through a run instead of sorting by wavelength at load time. The current PRISM profiles use `chn01`, `chn02`, `chn03` for the colour axes and `chn04` for the layer axis. Additional acquisition channels may be recorded without promoting them to decoding axes. A change in dye, optical setup or decoding axes requires an explicit mapping and an appropriate calibration or a new numerical profile. This is an optical qualification decision.

Create a reusable YAML file for the instrument and probe set, and reference it with `acquisition_profile` in a v2 run config. Only the first channel is shown below. The run needs records for all of its decoding and emitted channels.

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

Use explicit `unknown` or `null` for unavailable historical optical metadata. Use a calibrated or operator-selected sRGB triplet for `display_rgb`; its origin can be recorded as `display_rgb_source`. A monochrome filter image contains one intensity measurement per pixel. A display RGB derived from an emission band is a representative colour unless the acquisition is calibrated for colour reconstruction. The Python function `prism.acquisition.colorize_plane` uses the declared colour and rejects an unspecified colour.

For PRISM64 the acquisition profile must provide `calibration.unmixing` in channel-ID order and measured `pure_layer_min` and `pure_layer_ratio`. The layer-only assignment is handled separately from the triangular fit and carries a missing probability. Profile snapshots, declared axes and their SHA-256 are written under `readout/channel_manifest.json` and bound to the run receipts.

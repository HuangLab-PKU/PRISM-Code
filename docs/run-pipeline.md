# Run PRISM

Use one command from the repository root after installing the package.

```bash
python -m prism.pipeline --config run.yaml
```

A run config declares the numerical profile, run ID, panel and acquisition profile. Start from a stitched mosaic with `readout_config_dir`, or from raw spot intensities with `readout_import`. The latter writes a new canonical readout without changing the source. Keep an existing processed run intact and choose a new base directory for replays.

| Profile | Geometry and decoder | Required calibration |
| --- | --- | --- |
| `prism30_codebook_v1` | 30 slots, two layers, explicit codebook GMM | `prism30_raw_identity_v1` |
| `prism31_legacy_v1` | 30 colour words plus the layer-only slot | `prism31_legacy_optics_v1` |
| `prism46_v1` | 45 colour words plus the layer-only slot, exp20 recipe | `prism46_exp20_optics_v1` |
| `prism64_codebook_v1` | 63 colour words plus the layer-only slot, explicit calibrated codebook GMM | `prism64_run_calibrated_v1` |
| `vis31_5bit_single_acquisition_v1` | Five binary channels from one acquisition, PoSTcode | VIS numerical configuration |

The PRISM64 profile validates the 21 × 3 + 1 design and requires run-specific calibration. Its automated fit has fixture coverage. Qualification on a historical PRISM64 acquisition is separate. VIS currently starts from saved readout and retains its five-bit input declaration, rather than taking the four-channel PRISM optical profile.

## Import saved raw intensities

```yaml
schema: prism_run_v2
profile: prism46_v1
run_id: EXAMPLE
base_dir: ./replay
panel: panel.csv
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
calling:
  confidence_threshold: 0.8
```

The mapping is canonical name to original column. This mapping applies to the example's acquisition only. For a combined table with `Y` and `X`, omit `positions`. If it has an unlabeled pandas index, declare `index_column: 'Unnamed: 0'`. Separate position tables must provide exactly the matching unique integer spot IDs in row order. Use original readout intensities for import. Transformed and deduplicated archives may need separate recovery.

Panels are `probe,gene,class` CSVs with exactly one row per slot. Valid classes are `RNA`, `protein` and `unprinted`. Use `-` for an unprinted slot. PRISM30 and PRISM64 also require `codebook: path/to/codebook.csv`, with `gene` identifiers `PRISM_01` onward matching panel slot numbers and the four canonical grade columns. See [acquisition profiles](acquisition-profile.md).

For stitched readout, replace `readout_import` with `readout_config_dir`. Its `readout.yaml` maps an image filename to an output `chnXX` column. `--stage readout` runs the input stage by itself. `--stage calling` starts from already accepted canonical readout. `--resume` respects exact source and output receipts. `--audit` requests full table/link checks. For PRISM profiles, `publish_density: true` adds the optional spatial-cells density products when a stitched mosaic is present.

See [output layout](output_layout.md), [automatic QC](qc.md) and [manual gating](manual_gating.md).

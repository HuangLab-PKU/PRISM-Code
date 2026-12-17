**English** · [简体中文](run-pipeline.zh-CN.md)   |   [Documentation](README.md)

# Run PRISM

[Choose a codebook and layer design](codebooks.md) · PRISM30, 31, 45, 46, 63, 64

PRISM30 defaults to [assisted review](review.md). Manual mode skips GMM. Automatic mode runs unattended. Review mappings retain unassigned spots as `Other`.

## Publication numbering

The [default PRISM30 codebook](../configs/codebooks/prism30.csv) follows the [published reorder function](https://github.com/HuangLab-PKU/PRISM-Code/blob/publication-NBT-tag/scripts/gene_calling_1_preprocess.py#L206-L232). Each layer starts at the red vertex, follows the perimeter and ends with the three interior words.

| Colour landmark | Low G | High G |
| --- | --- | --- |
| R | PR1 | PR16 |
| Ye | PR5 | PR20 |
| B | PR9 | PR24 |
| Interior | PR13–15 | PR28–30 |

**Existing runs.** The [previous row-wise example](../configs/codebooks/legacy/prism30_rowwise.csv) assigns the blue corners to PR15 and PR30. Keep the original codebook, panel and revision for exact resume. For a new analysis match all four channel grades, then align the panel to the corresponding slots in a fresh run. Do not rename existing calls by row number. Changing the codebook seed order can also change the fitted assignments.

Custom codebooks retain their declared order. The optional PoSTcode ratio table uses the same 30 IDs followed by its separate `Pure_Cy3` class. The PRISM30 grid itself has no pure-layer slot. The numbering change does not reproduce historical optical correction, layer cuts or rejection of `Other`.

Use one command from the repository root after installing the package.

```bash
python -m prism.pipeline --config run.yaml
```

A run config declares the numerical profile, run ID, panel and acquisition profile. Start from a stitched mosaic with `readout_config_dir`, or from raw spot intensities with `readout_import`. The latter writes a new canonical readout without changing the source. Keep an existing processed run intact and choose a new base directory for replays.

| Profile | Geometry and decoder | Required calibration |
| --- | --- | --- |
| `prism30_review_v1` | Default, prepare layers before drawing or suggesting gates | `prism30_raw_identity_v1` |
| `prism31_review_v1` | 2 × 15 + pure G | `prism31_run_calibrated_v1` |
| `prism45_review_v1` | 3 × 15 | `prism45_raw_identity_v1` |
| `prism46_review_v1` | 3 × 15 + pure G | `prism46_run_calibrated_v1` |
| `prism63_review_v1` | 3 × 21 | `prism63_raw_identity_v1` |
| `prism64_review_v1` | 3 × 21 + pure G | `prism64_run_calibrated_v1` |
| `prism30_codebook_v1` | Legacy joint codebook GMM | `prism30_raw_identity_v1` |
| `prism31_legacy_v1` | 30 colour words plus the layer-only slot | `prism31_legacy_optics_v1` |
| `prism46_v1` | 45 colour words plus the layer-only slot, exp20 recipe | `prism46_exp20_optics_v1` |
| `prism64_codebook_v1` | 63 colour words plus the layer-only slot, explicit calibrated codebook GMM | `prism64_run_calibrated_v1` |
| `vis31_5bit_single_acquisition_v1` | Five binary channels from one acquisition, PoSTcode | VIS numerical configuration |

The PRISM64 profile validates the 21 × 3 + 1 design and requires run-specific calibration. Its automated fit has fixture coverage. Qualification on a historical PRISM64 acquisition is separate. VIS currently starts from saved readout and retains its five-bit input declaration, rather than taking the four-channel PRISM optical profile.

## Import saved raw intensities

Omitting `profile` selects PRISM30. Keep it explicit for reproducibility. Copy the [30-slot codebook](../configs/codebooks/prism30.csv) beside the YAML after confirming the design. PRISM30 and PRISM64 do not accept PRISM31/46 calling overrides.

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

The mapping is canonical name to original column. This mapping applies to the example's acquisition only. For a combined table with `Y` and `X`, omit `positions`. If it has an unlabeled pandas index, declare `index_column: 'Unnamed: 0'`. Separate position tables must provide exactly the matching unique integer spot IDs in row order. Use original readout intensities for import. Transformed and deduplicated archives may need separate recovery.

Panels are `probe,gene,class` CSVs with exactly one row per slot. Valid classes are `RNA`, `protein` and `unprinted`. Use `-` for an unprinted slot. PRISM30 and PRISM64 also require `codebook: path/to/codebook.csv`, with `gene` identifiers `PRISM_01` onward matching panel slot numbers and the four canonical grade columns. See [acquisition profiles](acquisition-profile.md).

## Start from stitched images

1. Place the [stitched input](data-architecture.md) in `BASE/EXAMPLE_processed/stitched/`. For Spotiflow on an OME mosaic install `python -m pip install -e ".[mosaic,spotiflow]"` and verify the GPU and model before processing.
2. Put a copy of [readout.yaml](../configs/readout.yaml) next to `run.yaml`. Use the same absolute `base_dir` in both files. In `run.yaml` replace the entire `readout_import` block with `readout_config_dir: .`. Keep the panel, codebook and acquisition profile.
3. Match image filenames to `chn01` through `chn04` using the actual optics. Update channel-keyed settings such as `detection_snr` too. Declare every emitted channel in the acquisition profile. Preserve the original detector, model and threshold for a replay. A null probability threshold uses the detector default.
4. Run the full command at the top of this page. The driver performs detection once. Do not run the standalone readout script first.

For local Spotiflow weights, set `detection_model_path` in `readout.yaml` to a complete model directory. If `run.yaml` also declares `detector_model_dir`, the paths resolve relative to their respective configuration files and must point to the same directory. Restore any missing local weights before retrying.

## Replay older PRISM31 and PRISM46 runs

Check the original profile. `prism31_legacy_v1` uses two layers of 15 colour slots with defaults `sg=3` and `pure_g_ratio=1`. `prism46_v1` uses three layers of 15 and its own optical calibration. Keep the last pure-G slot (PR31 or PR46) in the panel, even when marked `unprinted`. Run `python -m prism.pipeline --config run.yaml` with the original calibration and thresholds. Use a new output directory when switching to a [review profile](review.md).

## Resume and compare

Paths in `run.yaml` resolve relative to that file. For the PRISM profiles, `--stage readout` runs detection or import. Use `--stage calling` after accepting that stage. Use `--resume` with unchanged inputs, configuration and stage receipts. Add `--audit` for full table and provenance checks.

For an older run with `r01_ex*` headers, even if `prism_run_v1` loads, the stitched driver requires canonical channel names. To reuse the original detections choose a fresh `base_dir` and use the raw import example above. Keep the original panel, threshold and acquisition order. Compare the same spot population by `index` and inspect control counts and layer plots. Subsampling can change the fitted model. A successful subset run does not establish full-run agreement.

For posterior-based PRISM profiles, `publish_density: true` requests additional density products from spatial-cells and requires a stitched mosaic. Segmentation and expression matrices are separate downstream steps.

See [output layout](output_layout.md), [automatic QC](qc.md) and [manual gating](manual_gating.md).

## Compare an archived manual assignment

For a published dataset, begin with the exact raw spot table used by the annotator. Repeating detection can move or remove points. A table with a blank first header and columns `Y,X,R,Ye,B,G` can replace the example import block as follows, **only if the recorded axes match**.

```yaml
readout_import:
  intensity: original/raw_spot_intensity_value.csv
  intensity_state: raw
  index_column: "Unnamed: 0"
  channels: {chn01: Ye, chn02: B, chn03: R, chn04: G}
```

1. Check whether the original integer index survives in both tables. Verify X and Y for every matched ID. Several detections may share one coordinate. If stable IDs are unavailable, report ambiguous matches separately. Do not silently keep the first coordinate.
2. Verify each slot against its four grade values, including the layer. Two valid 30-row codebooks can enumerate the same colours in different orders. For example, a row-wise design and one that follows the perimeter agree at the first few slots but can disagree later. Use the actual design in a separate file. Do not infer slot identity from a filename or row count.
3. Check background subtraction, channel unmixing, gain, the colour denominator, intensity filters and the layer rule. PRISM30 uses identity correction unless calibrated explicitly. The historical plot may use a corrected blue channel and scaled G. A two-threshold rule that excludes a band cannot be reproduced with a single layer cut. Never declare transformed values as raw.
4. Compare the same spot population before comparing labels. Report the number absent from the reference, the fraction of hand-selected spots assigned the same target, and the fraction of `Other` assigned any target. A high posterior alone does not reproduce manual rejection. Inspect the [density display](manual_gating.md) before redrawing gates.

A gate document is bound to a particular run. Use the original coordinate transformation and layer membership for an exact historical replay. If you only have the old label table, treat it as a reference and draw new gates on the current run. Do not edit the source hashes.

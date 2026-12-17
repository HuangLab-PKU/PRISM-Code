**English** · [简体中文](codebooks.zh-CN.md)   |   [Documentation](README.md)

# PRISM codebooks

Select the physical design before assigning targets. The panel lists every designed slot, including unprinted controls. A 45-word acquisition uses PRISM45. A design with a separate 46th pure-G slot still uses PRISM46 if that slot was unprinted. Never infer this distinction from a run name or the number of expressed genes.

| Grade table | Review profile | Grid | Pure G | Acquisition calibration ID |
| --- | --- | --- | --- | --- |
| [PRISM30](../configs/codebooks/prism30.csv) | `prism30_review_v1` (default) | 2 × 15 | None | `prism30_raw_identity_v1` |
| [PRISM31](../configs/codebooks/prism31.csv) | `prism31_review_v1` | 2 × 15 | PR31 | `prism31_run_calibrated_v1` |
| [PRISM45](../configs/codebooks/prism45.csv) | `prism45_review_v1` | 3 × 15 | None | `prism45_raw_identity_v1` |
| [PRISM46](../configs/codebooks/prism46.csv) | `prism46_review_v1` | 3 × 15 | PR46 | `prism46_run_calibrated_v1` |
| [PRISM63](../configs/codebooks/prism63.csv) | `prism63_review_v1` | 3 × 21 | None | `prism63_raw_identity_v1` |
| [PRISM64](../configs/codebooks/prism64.csv) | `prism64_review_v1` | 3 × 21 | PR64 | `prism64_run_calibrated_v1` |

These tables encode optical grades only. The `gene` key is the zero-padded slot ID, such as `PRISM_09`. Put the real target in `panel.csv`. The table header order is R, Ye, G, B (`chn03,chn01,chn04,chn02`). Use the channel IDs when joining. The first three canonical channels Ye, B and R sum to 4 grades for the 15-word grid and 5 for the 21-word grid.

## Check the triangle

Each layer follows the [publication permutation](https://github.com/HuangLab-PKU/PRISM-Code/blob/publication-NBT-tag/src/gene_calling/legacy/gene_calling_GMM.py#L152-L160). Verify the vertices before reusing masks.

| Positions in R / Ye / B order | Low | Middle (three layers only) | High |
| --- | --- | --- | --- |
| 30 / 31 | 1 / 5 / 9 | — | 16 / 20 / 24 |
| 45 / 46 | 1 / 5 / 9 | 16 / 20 / 24 | 31 / 35 / 39 |
| 63 / 64 | 1 / 6 / 11 | 22 / 27 / 32 | 43 / 48 / 53 |

The six interior positions of the 21-word grid use the recorded order. A generic spiral would exchange several targets. The extra pure-G word is `(0,0,1,0)` for PR31 and `(0,0,2,0)` for PR46 and PR64 in R, Ye, G, B order. It has no coordinate on a colour triangle.

## Run a complete synthetic example

```bash
python -m examples.panel_demo practice45 --size 45
python -m prism.pipeline --config practice45/run.yaml --run-id DEMO --audit
python -m prism.gating --config practice45/run.yaml serve --port 8765
```

Open http://127.0.0.1:8765/ and switch between three layers. Each has 15 targets and 3,000 detections in this fixture. For another design change `--size` and choose a fresh directory. To create just a grade table, use `python -m prism.codebooks 45 new/prism45.csv`. The generator refuses to overwrite files.

## Configure real runs

Use [the run guide](run-pipeline.md), [acquisition settings](acquisition-profile.md) and [review modes](review.md). Replace the example input, calibration, codebook and panel together. Never copy synthetic thresholds into an experiment without verification.

- Use two boundaries for two layers. **Three layers require four strictly increasing boundaries** in `calling.layer_band`. With `[a,b,c,d]`, scores ≤ a, b through c inclusive, and ≥ d belong to the three layers. The two open intervals are excluded. The GUI shows four controls and two amber bands. A full assisted or automatic run produces six layer PNGs and 17 QC images overall for three layers.
- By default the score is G/A after blue subtraction and gains. When explicitly calibrated, `g_ye_factor` multiplies the score by exp(factor × Ye/A), then `b_g_factor` multiplies blue by exp(factor × corrected score) before colour renormalization. Both default to zero. Enter boundaries on this score scale before any historical log transforms.
- For pure-G review, use a v2 acquisition profile with positive `calibration.pure_layer_min` and `calibration.pure_layer_ratio`. A measured full-rank 4 × 4 `calibration.unmixing` in canonical channel order is required for PRISM64 and optional for PRISM31/46. The pure-G test uses unmixed signals before grid corrections. G must reach the minimum and exceed the ratio times the colour sum. Avoid applying the same correction twice.
- Even in manual mode, these detections follow the explicit pure-G rule and stay outside polygon editing. Printed slots get `call_source=pure_layer`. Unprinted slots give `Other` with `pure_unprinted`. A blank posterior is expected. Check the separate count in `review.json`. Templates require identical design and calibration.
- Existing `prism31_legacy_v1` and `prism46_v1` retain their native optics and fixed slot order. If supplied, their codebook must match that order. `prism64_codebook_v1` retains joint fitting. These profiles are separate from review modes. A grade table alone cannot qualify a new optical setup.

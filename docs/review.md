**English** · [简体中文](review.zh-CN.md)   |   [Documentation](README.md)

# PRISM review

[Choose a codebook and layer design](codebooks.md) · PRISM30, 31, 45, 46, 63, 64

Start with the [image walkthrough](walkthrough.md) or [raw tables](run-pipeline.md). The following two-layer example uses the default profile `prism30_review_v1`. The explicit `prism30_codebook_v1` profile retains joint four-channel fitting and its original outputs. Keep old inputs, codebooks and software revisions for replay. Select the matching review profile for each panel. VIS has a separate workflow.

## Choose one mode in run.yaml

| `mode` | What runs after readout | State in `validation.json` |
| --- | --- | --- |
| `manual` | Prepare neutral layers and stop before any mixture fit. Draw or import gates. | `AWAITING_GATES` |
| `assisted` (default) | Prepare the same layers. Propose gates from density or a reviewed template. Inspect `mapping_suggested.csv`. | `AWAITING_REVIEW` |
| `automatic` | Fit and apply the same density gates unattended. Inspect `mapping_automatic.csv`. | `AUTOMATIC_COMPLETE` |

No mode launches a browser. Only review profiles accept these options. If an existing config omitted `profile`, make the old profile explicit before reproducing it. Use a new output directory for changed recipes.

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

This excerpt extends the [complete input declaration](run-pipeline.md#import-saved-raw-intensities). These defaults suit the synthetic example. Verify the optics on your acquisition. Always supply raw intensities. The acquisition calibration ID describes the input. Confirm the four grade columns and publication slot order before interpreting calls.

## Prepare and inspect the point clouds

For additional layers or a pure-G slot, follow [the panel-specific rules](codebooks.md).

1. Subtract `blue_from_g × G` from B and floor at zero. Apply positive gains in canonical Ye, B, R, G order. A is the sum of the three corrected colour channels.
2. Retain A > 0, A + G ≥ `min_total` and, if specified, A ≤ `max_colour`. Inspect the raw views and corrected channel histograms. A filtered spot cannot re-enter by editing a layer cut.
3. Assign low G at G/A ≤ the first boundary, high G at G/A ≥ the second. The open interval is unassigned. The geometry is frozen before fitting. A point in the gap can re-enter a layer when you change the cuts online. The underlying automatic tables stay unchanged.
4. Inspect `review.json` and [QC](qc.md). The unlabelled scatter and density pairs are drawn from all intensity-eligible points in each layer. Check weak peaks, vertices, splits and empty slots against the design. A high posterior alone is insufficient.

For the historical E13.5 numerical geometry used during development, the run-specific overrides were `blue_from_g: 0.25`, `gains: [1, 1, 1, 2.5]`, `min_total: 500`, `max_colour: 20000` and `layer_band: [0.10, 0.20]`. These observations apply to that archived table. The original numerical rectangles and a polygon editor can disagree on floating-point boundaries.

## Review and export

```bash
python -m prism.pipeline --config run.yaml --audit
python -m prism.gating --config run.yaml serve --port 8765
```

Open http://127.0.0.1:8765/ on the same machine. Adjust **Density range** to see the peaks. In **Adjust layers**, the amber interval separates low and high G. Adjusting it changes membership, so review all layers again. **Flagged targets only** filters the list by the original diagnostics. Check unflagged gates too. Click a saved gate to move vertices, remove it to redraw, or choose **Start blank**. **Restore suggestions** reloads the initial draft. A proposal may be missing when evidence is weak. Unprinted controls cannot receive target gates.

Save the reviewed JSON with **Download gates**. For a separate checked delivery use:

```bash
python -m prism.gating --config run.yaml finalize --gates prism_gates.json --directory reviewed
```

This writes the gate document, `mapping_manual.csv`, counts, QC, spatial panels and a final `validation.json` receipt into a new directory. Check the receipt before using the files. The original run stays frozen. For a CSV alone use [apply or apply-masks](manual_gating.md). In this profile all mappings contain one row per original ID. `probe=0`, `Gene=Other` means no target. Inspect `call_source` for `intensity`, `layer_gap` or `outside_gates`. Filter to `probe > 0` for target analyses. Gate exports have no model posterior. Q20 density delivery is unavailable for these calls.

## Reuse a reviewed template

```bash
python -m prism.gating --config run.yaml template --gates prism_gates.json --output reference.json
```

In the next section's config, use `mode: assisted` and `template: reference.json`. The template path is relative to that config. The panel, grade table and acquisition files must have matching content hashes, and the calibration and layer settings must agree. Edited gate cuts travel with the template. A run-bound gate file remains valid only for its original source.

The transfer estimates a median shift and independent axis scaling from points inside each old gate. It limits expansion or contraction to 20%. Missing support, unstable widths, out-of-view geometry and conflicting targets require review. Displacements over 0.075 colour units are held for redrawing. Inspect `gate_diagnostics.json` and compare neighbouring peaks before accepting a gate. Transferring a template never certifies another section.

## How suggestions are made

Within each layer a codebook-anchored isotropic mixture uses up to 50,000 reproducibly sampled points. Centres may move up to 42% of their nearest-neighbour spacing. The full layer supplies the density grid. Candidate cells require posterior support, bounded distance and local contrast. A connected contour around each supported peak forms the editable gate. Weak, hollow, ambiguous or overlapping proposals can be withheld. The final selector operates on continuous spot coordinates. `posterior` controls the proposal grid, not per-spot probabilities.

Check sensitivity and calls among manual negatives separately on held-out sections. The automatic mode is a screening tool. The manual reference remains the comparator for biological review.

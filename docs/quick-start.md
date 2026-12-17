**English** · [简体中文](quick-start.zh-CN.md)   |   [Documentation](README.md)

# Quick start

PRISM30 defaults to [assisted review](review.md). Manual mode skips GMM. Automatic mode runs unattended. Review mappings retain unassigned spots as `Other`.

Start in the PRISM-Code checkout with Python 3.10 or newer. The [installation guide](installation.md) covers optional detectors, mosaic formats and segmentation.

## Run a synthetic example

This [generator](../examples/prism30_demo.py) creates two raw tables, a 30-slot panel, an acquisition profile, a copy of the PRISM30 codebook and a run configuration. No image download, GPU, detector weights or private package is required for this example.

```bash
python -m pip install -e .
python -m examples.prism30_demo prism_demo
python -m prism.pipeline --config prism_demo/run.yaml --run-id DEMO
```

The generator requires a **new** directory. To repeat the example from scratch, change `prism_demo` in both commands. Each of the 30 synthetic targets contributes 200 points. Use this example to check file handling and plotting only.

Look under `prism_demo/DEMO_processed/`.

| Check | Expected result |
| --- | --- |
| `readout/validation.json` | 6,000 input spots, 30 printed slots and the diagnostic figure list |
| `readout/mapping_suggested.csv` | One draft row per input ID. Check `call_source` and review gates before use. |
| `readout/figures/` | 13 PNGs including four 800 × 700 plots, `1-layer1.png` through `2-layer2.png` |
| `readout/readout_qc.png` and `readout/gene_calling_qc.png` | [QC reports](qc.md) with matching JSON files |
| `logs/prism30/gene_counts.csv` | Counts for all 30 slots |

To review the colour space, run `python -m prism.gating --config prism_demo/run.yaml serve --port 8765` and follow the [manual gating guide](manual_gating.md). Manual assignments are separate from the automatic mapping.

For an end-to-end example including detection, gate downloads and DAPI segmentation, follow the [image walkthrough](walkthrough.md).

## Use your own data

1. Choose the [numerical profile](run-pipeline.md) for your panel and optics. Replace the synthetic targets and [acquisition metadata](acquisition-profile.md). Keep unprinted slots in the panel.
2. For **raw spot tables**, configure `readout_import` and verify the column mapping against the original acquisition. For **stitched images**, use `readout_config_dir` instead and install the detector and format extras. See [input setup](run-pipeline.md#start-from-stitched-images).
3. Run `python -m prism.pipeline --config run.yaml --audit`. Check the [output layout](output_layout.md), control calls and plots before interpreting counts. [Segmentation and cell analysis](detailed-usage.md) are separate steps.

[Published datasets](../README.md#data-sources) may use historical column names or image layouts. Raw tiles require upstream stitching before image readout.

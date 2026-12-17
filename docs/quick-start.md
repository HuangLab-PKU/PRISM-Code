# Quick start

Start in the PRISM-Code checkout with Python 3.10 or newer. The [installation guide](installation.md) covers optional detectors, mosaic formats and segmentation.

## Run a synthetic example

This [generator](../examples/prism46_demo.py) creates two raw tables, a 46-slot panel, an acquisition profile and a run configuration. No image download, GPU, detector weights or private package is required for this example.

```bash
python -m pip install -e .
python -m examples.prism46_demo prism_demo
python -m prism.pipeline --config prism_demo/run.yaml --run-id DEMO --audit
```

The generator requires a **new** directory. To repeat the example from scratch, change `prism_demo` in both commands. The synthetic controls deliberately contain signal. Use this example to check file handling and plotting only.

Look under `prism_demo/DEMO_processed/`.

| Check | Expected result |
| --- | --- |
| `readout/validation.json` | 21,400 input spots, 43 printed slots and technical acceptance pending visual review |
| `readout/mapping_gmm.csv` | One row per called spot. Join to positions by `index`, since filtering changes the row count. |
| `readout/figures/` | Six 800 × 700 plots, `1-layer1.png` through `2-layer3.png` |
| `readout/readout_qc.png` and `readout/gene_calling_qc.png` | [QC reports](qc.md) with matching JSON files |
| `logs/prism46/gene_counts.csv` | Counts for all 46 slots, including unprinted controls |

To review the colour space, run `python -m prism.gating --config prism_demo/run.yaml serve --port 8765` and follow the [manual gating guide](manual_gating.md). Manual assignments are separate from the automatic mapping.

## Use your own data

1. Choose the [numerical profile](run-pipeline.md) for your panel and optics. Replace the synthetic targets and [acquisition metadata](acquisition-profile.md). Keep unprinted slots in the panel.
2. For **raw spot tables**, configure `readout_import` and verify the column mapping against the original acquisition. For **stitched images**, use `readout_config_dir` instead and install the detector and format extras. See [input setup](run-pipeline.md#start-from-stitched-images).
3. Run `python -m prism.pipeline --config run.yaml --audit`. Check the [output layout](output_layout.md), control calls and plots before interpreting counts. [Segmentation and cell analysis](detailed-usage.md) are separate steps.

[Published datasets](../README.md#data-sources) may use historical column names or image layouts. Raw tiles require upstream stitching before image readout.

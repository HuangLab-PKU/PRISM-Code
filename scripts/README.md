**English** · [简体中文](README.zh-CN.md)   |   [Documentation](../docs/README.md)

# Stage commands

For a new run, use [the configured driver](../docs/run-pipeline.md). It performs detection or import, calling and QC. The scripts here expose individual tasks.

| Command from the checkout root | When to use it |
| --- | --- |
| `python scripts/readout.py EXAMPLE --config-dir configs` | Standalone detection on stitched images. Set `base_dir` in the selected `readout.yaml`. |
| `python scripts/gene_calling.py --config run.yaml` | Calling only, after an accepted driver readout. Equivalent to `python -m prism.pipeline --config run.yaml --stage calling`. |
| `python scripts/segment_dapi.py EXAMPLE --base-dir /path/to/processed` | DAPI segmentation for an existing run. |
| `python scripts/calibrate_channels.py --help` | Estimate a correction matrix for the generic classifier. |

For manual review use [the gate editor](../docs/manual_gating.md). Historical commands now live in [the archive](../archive/README.md).

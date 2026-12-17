**English** · [简体中文](output_layout.zh-CN.md)   |   [Documentation](README.md)

# Processed run output layout

PRISM30 defaults to [assisted review](review.md). Manual mode skips GMM. Automatic mode runs unattended. Review mappings retain unassigned spots as `Other`.

New runs keep scientific products and resumable execution evidence separate:

- `stitched/`: final image products.
- `readout/`: `intensity.csv`, `position.csv`, method-specific `mapping_*.csv`, readout and gene-calling QC figures/JSON, required model metadata, optionally one `density_Q20/` directory and `density_Q20_all.tif` with the standard Thermal LUT.
- `segmented/` (separate downstream steps): accepted masks, cell positions, spot assignments and cell-expression matrices.
- `logs/`: runtime logs (`readout/readout.log`), stage receipts, observation checks, failed-registration diagnostics (`registration_history/registration_unresolved.json`).
- `archive/`: superseded products, fitting intermediates and `observation_repair/`; historical pointer transactions live under `archive/result_history/`.

Acquisition/codebook inputs, solved registration transforms and current published-result pointers remain authoritative inputs at their established locations. A successful process or a tidy folder does not replace source-bound scientific acceptance.

Use the producing revision to resume a legacy numerical checkpoint. For a new
run with the canonical schema, import the old raw readout into a fresh output
directory. Preserve source data and receipt hashes. Explicit caller-selected
custom outputs remain caller-owned.

PRISM30 writes stage records and counts to `logs/prism30/` and labelled spots to `archive/prism30_intermediates/`. Keep that table for manual review.

PR31 and PR46 use `logs/prism31/` and `logs/prism46/` for receipts, with their own intermediate tables in `archive/`. Both write `mapping_gmm.csv`. VIS writes `mapping_postcode.csv`. Historical `spots_called.csv` is for compatibility reads only.

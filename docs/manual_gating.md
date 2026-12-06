# Manual colour-space gating

Manual review runs independently from automated calling. Start with a run that has completed its GMM stage and has the per-layer scatter/density figures. The editor works in a standard browser without an account, server, GUI framework or network dependency.

```bash
python -m prism.gating --config run.yaml export --directory gate_review
```

Open `gate_review/index.html`. Pick a view, layer and target, then click or tap around the cluster. Close each polygon and download the gate document.

```bash
python -m prism.gating --config run.yaml apply --gates prism_gates.json --output mapping_manual.csv
```

The gate document stores continuous colour-space coordinates and is tied to the run, acquisition, panel, raster scale, positions and labelled spots. Applying gates checks these inputs and refuses conflicting assignments. Existing outputs are protected. The manual mapping has an empty probability field because geometry alone does not provide a calibrated score. Keep the offline export with the project data when it contains sensitive material.

**English** · [简体中文](manual_gating.zh-CN.md)   |   [Documentation](README.md)

# Manual colour-space gating

PRISM30 defaults to [assisted review](review.md). Manual mode skips GMM. Automatic mode runs unattended. Review mappings retain unassigned spots as `Other`.

Review the prepared layers directly, or reopen a legacy GMM colour space. The automatic
workflow never starts the editor or waits for review. The supported polygon and
lasso workflow replaces the desktop PySimpleGUI extra. Old GUI scripts and the
NBT release remain available for reproducing historical KDE and mask workflows.

For `prism30_review_v1`, use **Start blank** for manual gates or edit the initial proposals. [Finalize a reviewed delivery](review.md#review-and-export) independently of the draft.

## Run on a server

On the machine that has the data, start a session for one run.

```bash
python -m prism.gating --config run.yaml serve --port 8765
```

The server listens on loopback and exposes only the workspace configured at
launch. For remote access, forward the loopback port over SSH, then visit
`http://127.0.0.1:8765/` on the client. An authenticated HTTPS reverse proxy
restricted to authorized users can publish the same service. Preserve the
request Host, pass its exact public HTTPS origin with `--origin`, and avoid
public or unauthenticated access to unpublished data.

```bash
ssh -N -L 8765:127.0.0.1:8765 operator@analysis-server
```

Switch layers and scatter/density views, zoom, pan, search the target list and
draw polygons or a lasso. Open an existing gate to move vertices or change its
assigned target. Download or reopen a gate document to continue editing.

**Adjust layers** shows the continuous layer score as a histogram. Drag a cut
or enter a value to preview the revised layers; **Restore run split** returns
to the original assignments. Revised layers use a new density raster from the
same points used for selection. The gate document retains the manual cuts, and
the original automatic results are never rewritten. A cut-only document can
be saved and reopened for review. Gene export requires at least one gate.

The blue overlay and live counts use the same selection as export. Spots hidden
from the layer or outside the plotted extent cannot be selected. The display
combines selected spots in a single raster pixel when their projections overlap.
Conflicts between targets are reported with layer, probe and affected spot count.
The server loads the point data once, uses a bounded cache of gate selections
and returns an overlay raster instead of sending the point table to the browser.

Only for a legacy run with an automatic mapping, select **Trim existing calls** to
restrict the touched targets to their matching spots, or **Relabel selected
spots** to replace assignments inside the polygons. Other automatic calls remain
in the result. **Gated spots only** returns just the selected rows on legacy profiles. PRISM30 review exports the entire input with explicit Other rows.
Human-selected calls have a blank probability. Direct pure-layer calls may also lack a posterior. Applying a review downloads
a ZIP with a separate mapping, the gate document and a provenance receipt. It
writes no results to the source run.

## Offline and reproducible replay

```bash
python -m prism.gating --config run.yaml export --directory gate_review
```

Open `gate_review/index.html`. If local files are blocked, run `python -m http.server 8766 --bind 127.0.0.1 --directory gate_review` and visit http://127.0.0.1:8766/. Pick a view, layer and target, then click or tap around the cluster. Close each polygon and download the gate document.

```bash
python -m prism.gating --config run.yaml apply --gates prism_gates.json --output mapping_manual.csv
```

The gate document stores continuous colour-space coordinates and is tied to the
run, acquisition, panel, rasters, positions and labelled spots. The CLI uses the
same selector as the browser and records a sidecar receipt for the exported CSV.
Keep offline exports with the project data when they contain sensitive material.


## Import masks drawn in a desktop GUI

Use `export` above **before drawing**. Keep `manifest.js` and the original layer PNGs together. Draw on a copy of an exported image and save a separate binary grayscale PNG at the original size. White (255) selects spots and black (0) excludes them. Do not resize, crop or save a screenshot. Check the mask overlay against its source before import.

```bash
python -m prism.gating --config run.yaml apply-masks --bundle gate_review --mask 2-layer1.png 1 mask_1.png --output mapping_masks.csv
```

Each `--mask` takes the original image filename, a **panel probe number** and the mask path. Repeat the option for multiple masks. In `2-layer1.png`, 2 is the view and 1 is the first layer. A historical cluster label may differ from the probe number. Check the panel and original label mapping explicitly.

This command checks the exported run and image hashes. A bare PNG cannot prove which image it was drawn on. Only import masks whose origin you know. With a different raster, layer split or source run, redraw on a fresh export. Use the [paper version](https://github.com/HuangLab-PKU/PRISM-Code/tree/publication-NBT-tag) for original desktop sessions.

Masks assign only visible spots. PRISM30 review also reports Other rows. All spots sharing a selected pixel are included. Masks for one target are combined. Conflicting targets, empty selections, unknown probes and unprinted probes are rejected. The receipt records image names and mask hashes. Existing files are never replaced. Use browser polygons for trim, relabel or revised layer cuts.

## Adjust density without changing a gate

In **Density**, the editor rebuilds a count grid from visible spots. Each bin covers 2 × 2 pixels of a standard 800 × 700 layer. The display uses the original plot extent. It can recover differences hidden by saturation in the saved PNG because it uses counts before colour mapping.

- Start with **Log** and **Reset** for the full count range. If a very bright bin hides weaker clusters, lower **White** until the faint peaks appear. Raise it again if neighbouring peaks look fused. The readout shows how many bins exceed white.
- Raise **Black** to suppress a diffuse background. Use **Linear** to compare intense peaks. Drag the logarithmically spaced sliders or type counts and press Enter. Match the two limits and scale across layers for direct comparison.
- Black and white points are remembered per layer during this session. The controls affect the density display only. They leave spot IDs, gate vertices, assignments, stored PNGs and exported JSON unchanged. **Adjust layers** changes which spots belong to each layer and is a separate operation.

Re-export old offline bundles to obtain the controls. Keep the original run and gate files. A flattened PNG alone cannot recover clipped counts.

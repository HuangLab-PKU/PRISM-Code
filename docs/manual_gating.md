# Manual colour-space gating

Manual review is an optional tool for a prepared GMM colour space. The automatic
workflow never starts the editor or waits for review. The supported polygon and
lasso workflow replaces the desktop PySimpleGUI extra. Old GUI scripts and the
NBT release remain available for reproducing historical KDE and mask workflows.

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

When an automatic mapping is available, select **Trim existing calls** to
restrict the touched targets to their matching spots, or **Relabel selected
spots** to replace assignments inside the polygons. Other automatic calls remain
in the result. **Gated spots only** exports manual selections by themselves.
Only human-selected calls have a blank probability. Applying a review downloads
a ZIP with a separate mapping, the gate document and a provenance receipt. It
writes no results to the source run.

## Offline and reproducible replay

```bash
python -m prism.gating --config run.yaml export --directory gate_review
```

Open `gate_review/index.html`. Pick a view, layer and target, then click or tap around the cluster. Close each polygon and download the gate document.

```bash
python -m prism.gating --config run.yaml apply --gates prism_gates.json --output mapping_manual.csv
```

The gate document stores continuous colour-space coordinates and is tied to the
run, acquisition, panel, rasters, positions and labelled spots. The CLI uses the
same selector as the browser and records a sidecar receipt for the exported CSV.
Keep offline exports with the project data when they contain sensitive material.

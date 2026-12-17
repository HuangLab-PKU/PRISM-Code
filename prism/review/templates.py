"""Explicit promotion of reviewed gates and bounded, local transfer."""

import hashlib
import json
from pathlib import Path

import numpy as np

from prism.gating import GateWorkspace, MAX_GATE_BYTES, polygon_vertices
from .contract import design


def _moments(points):
    """Robust centre and per-axis extent in the fixed colour frame."""
    lo, center, hi = np.quantile(points, [.16, .5, .84], axis=0)
    return center, np.maximum((hi - lo) / 2, .005)


def save_template(ctx, gates_path: Path, output: Path):
    if not ctx.review:
        raise ValueError("Templates require a calibrated PRISM review")
    with gates_path.open("rb") as stream:
        data = stream.read(MAX_GATE_BYTES + 1)
    if len(data) > MAX_GATE_BYTES:
        raise ValueError("Gate document is too large")
    doc = json.loads(data)
    ws = GateWorkspace(ctx, load_baseline=False)
    _, counts, conflicts = ws.assignments(doc)
    if conflicts or any(not entry["count"] for entry in counts):
        raise ValueError("Resolve conflicts and empty gates before creating a template")
    cuts = ws.cuts(doc)
    records = []
    for gate in doc["gates"]:
        v = polygon_vertices(gate["vertices"], ws.lower, ws.upper)
        rows = ws.select(gate["layer"], v, cuts)
        center, spread = _moments(ws.points[rows])
        records.append(dict(layer=gate["layer"], probe=gate["probe"],
                            vertices=v.tolist(), center=center.tolist(), spread=spread.tolist()))
    payload = dict(schema="prism_template_v1", design=design(ctx), source=ws.source,
                   gates_sha256=hashlib.sha256(data).hexdigest(), layer_cuts=cuts, gates=records)
    ws.ensure_current()
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


def transfer(ws, template, cfg):
    if (not isinstance(template, dict) or template.get("schema") != "prism_template_v1"
            or template.get("design") != design(ws.ctx)):
        raise ValueError("Template requires the same panel, codebook, optics and calibration")
    gates = template.get("gates")
    if not isinstance(gates, list) or not 1 <= len(gates) <= 128:
        raise ValueError("Invalid template gate count")
    cuts = ws.cuts(template)
    adjusted, flags = [], {}
    for gate in gates:
        slot, layer = gate["probe"], gate["layer"]
        if (type(slot) is not int or type(layer) is not int or layer not in ws.rows
                or slot not in ws.ctx.panel
                or ws.review["slot_layers"][str(slot)] != layer
                or ws.ctx.classes[slot] == "unprinted"):
            raise ValueError("Template slot and layer differ from the panel")
        v = polygon_vertices(gate["vertices"], ws.lower, ws.upper)
        center, spread = (np.asarray(gate[k], dtype=float) for k in ("center", "spread"))
        if (center.shape != (2,) or spread.shape != (2,) or not np.isfinite(center).all()
                or not np.isfinite(spread).all() or (spread <= 0).any()):
            raise ValueError("Invalid template geometry")
        rows = ws.select(layer, v, cuts)
        if len(rows) < cfg.min_spots:
            flags[slot] = "missing support"
            continue
        new, width = _moments(ws.points[rows])
        delta = new - center
        scale = width / spread
        if np.linalg.norm(delta) > .075 or np.any((scale < .4) | (scale > 2.5)):
            flags[slot] = "unstable: redraw"
            continue
        # A local affine update cannot move a support region into another layer.
        moved = new + (v - center) * np.clip(scale, .8, 1.2)
        if (moved < ws.lower).any() or (moved > ws.upper).any():
            flags[slot] = "outside view"
            continue
        flags[slot] = "check shift" if np.linalg.norm(delta) > .03 else "transferred"
        adjusted.append(dict(layer=layer, probe=slot, vertices=moved.tolist()))
    return adjusted, flags, cuts

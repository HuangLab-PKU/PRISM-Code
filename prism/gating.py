"""Export or apply manual colour-space gates independently of automatic calling."""

import argparse
import base64
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from threading import Lock

from matplotlib.path import Path as Polygon
import numpy as np
import pandas as pd
import yaml

from .run_context import load_context
from .review import contract
from .codebooks import DESIGNS
from .review.geometry import band_layers

MAX_GATE_BYTES = 384 * 1024
MAX_VERTICES = 256
MODES = {"gates_only", "trim", "relabel"}

def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def implementation_fingerprint():
    root = Path(__file__).parent
    files = [root / n for n in ("gating.py", "gating_server.py", "gate_editor.html", "gate_editor.js")]
    files.extend(sorted((root / "review").glob("*.py")))
    return {path.relative_to(root).as_posix(): digest(path) for path in files}


def source_files(ctx):
    figures = ctx.read_dir / "figures"
    sidecar = figures / "layer_figures.yaml"
    meta = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    if meta["run_id"] != ctx.run_id:
        raise ValueError("Gate raster belongs to a different run")
    rasters = [f"{view}-layer{int(index)}.png" for index in meta["layers"] for view in (1, 2)]
    extra = {}
    if ctx.review:
        extra = {"review": ctx.read_dir / "review.json",
                 "codebook": ctx.resolve(ctx.config["codebook"])}
        report = contract.read_json(extra["review"])
        if "pure_layer" in report:
            extra["pure_layer"] = ctx.work_dir / "pure_layer.csv"
        if report["design"] != contract.design(ctx):
            raise ValueError("Review calibration, codebook or panel changed")
    return meta, {
        **extra,
        "run_config": ctx.config_path,
        "coordinates": ctx.work_dir / "intensity_labeled.csv",
        "positions": ctx.read_dir / "position.csv",
        "panel": ctx.panel_path,
        "raster": sidecar,
        **{name: figures / name for name in rasters},
    }


def gate_source(ctx):
    meta, paths = source_files(ctx)
    source = {
        "run_id": ctx.run_id,
        "profile": ctx.config["profile"],
        "acquisition_sha256": ctx.acquisition_sha256,
        "images_sha256": {},
    }
    for name, path in paths.items():
        if name.endswith(".png"):
            source["images_sha256"][name] = digest(path)
        else:
            source[f"{name}_sha256"] = digest(path)
    if (source["run_config_sha256"] != ctx.config_sha256 or source["panel_sha256"] != ctx.panel_sha256
            or (ctx.acquisition_path and digest(ctx.acquisition_path) != ctx.acquisition_sha256)):
        raise ValueError("Gate document does not match the run: recipe changed after loading")
    return source, meta


def manifest(ctx, source, meta, *, server=False, baseline=None, layer_score=None):
    layers = {}
    for index, info in meta["layers"].items():
        images = [f"{view}-layer{int(index)}.png" for view in (1, 2)]
        layers[int(info["G_layer"])] = images
    names = {probe: gene for probe, gene in ctx.panel.items()
             if ctx.classes[probe] != "unprinted"
             and not (ctx.review and DESIGNS[ctx.profile.slots].pure and probe == ctx.profile.slots)}
    return {
        "source": source,
        "layers": layers,
        "x_range": meta["XRANGE"],
        "y_range": meta["YRANGE"],
        "width": meta["width_px"],
        "height": meta["height_px"],
        "panel": names,
        "server": server,
        "baseline_mapping_sha256": baseline,
        "layer_score": layer_score,
    }


def density_counts(workspace, layer, cuts=None):
    """Return unclipped little-endian counts, in the editor's top-left frame."""
    rows, _ = workspace.layer_rows(layer, cuts)
    w, h = workspace.meta["width_px"], workspace.meta["height_px"]
    pixels = np.bincount(workspace.raster_pixels[rows], minlength=w * h)
    counts = pixels.reshape(h, w)
    if w % 2 == 0 and h % 2 == 0:
        counts = counts.reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3))
    return {
        "width": counts.shape[1], "height": counts.shape[0],
        "counts": base64.b64encode(counts.astype("<u4").tobytes()).decode("ascii"),
    }


def density_data(workspace):
    """Prepare the same count rasters for the server and the offline bundle."""
    from matplotlib import colormaps

    palette = colormaps["inferno"](np.linspace(0, 1, 256), bytes=True)
    return {
        "palette": palette[:, :3].tolist(),
        "layers": {k: density_counts(workspace, k) for k in workspace.rows},
    }


def add_review_data(workspace, bundle):
    if not workspace.review:
        return
    bundle["review"] = workspace.review
    bundle["panel_size"] = workspace.ctx.profile.slots

    path = workspace.ctx.read_dir / "suggestions.json"
    if path.is_file() and workspace.review["mode"] != "manual":
        suggestions = contract.read_json(path)
        if suggestions["source"] != workspace.source:
            raise ValueError("Suggested gates no longer match this run")
        cuts = workspace.cuts(suggestions)
        if cuts and not bundle["server"]:
            bundle["adjusted_density"] = {
                k: density_counts(workspace, k, cuts) for k in workspace.rows
            }
        bundle["suggestions"] = suggestions
        bundle["diagnostics"] = contract.read_json(path.with_name("gate_diagnostics.json"))


def export_bundle(ctx, directory):
    workspace = GateWorkspace(ctx, load_baseline=False)
    bundle = manifest(ctx, workspace.source, workspace.meta)
    bundle["density"] = density_data(workspace)
    add_review_data(workspace, bundle)
    workspace.ensure_current()
    figures = ctx.read_dir / "figures"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "manifest.js").write_text(
        "window.prismGateBundle = " + json.dumps(bundle, ensure_ascii=True) + ";\n",
        encoding="utf-8",
    )
    shutil.copyfile(Path(__file__).with_name("gate_editor.html"), directory / "index.html")
    shutil.copyfile(Path(__file__).with_name("gate_editor.js"), directory / "gate_editor.js")
    for images in bundle["layers"].values():
        for image in images:
            shutil.copyfile(figures / image, directory / image)


def _stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def polygon_vertices(value, lower, upper):
    error = "Gate needs 3–256 distinct finite vertices inside its plot"
    if not isinstance(value, list) or not 3 <= len(value) <= MAX_VERTICES:
        raise ValueError(error)
    try:
        vertices = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(error) from None
    if (vertices.shape != (len(value), 2) or not np.isfinite(vertices).all()
            or np.any(vertices < lower) or np.any(vertices > upper)
            or len(np.unique(vertices, axis=0)) != len(vertices)):
        raise ValueError(error)
    x, y = vertices.T
    area = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    if abs(area) <= 1e-14:
        raise ValueError("Gate polygon has zero area")
    edges = np.roll(vertices, -1, axis=0) - vertices
    if np.any(np.sum(edges * edges, axis=1) <= 1e-24):
        raise ValueError("Gate contains a zero-length edge")
    for i, edge in enumerate(edges):
        j = np.arange(i + 2, len(edges) - (i == 0))
        if not len(j):
            continue
        a, b = vertices[i], vertices[i] + edge
        c, d = vertices[j], vertices[j] + edges[j]
        bbox = np.all(np.maximum(np.minimum(a, b), np.minimum(c, d))
                      <= np.minimum(np.maximum(a, b), np.maximum(c, d)), axis=1)
        cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        intersects = (cross(edge, c - a) * cross(edge, d - a) <= 0
                      ) & (cross(edges[j], a - c) * cross(edges[j], b - c) <= 0)
        if np.any(bbox & intersects):
            raise ValueError("Gate polygon intersects itself")
    return vertices if area > 0 else vertices[::-1]


class GateWorkspace:
    """One bound, read-only run. Preview and export share spot selection."""

    def __init__(self, ctx, *, load_baseline=True):
        self.ctx = ctx
        self.meta, paths = source_files(ctx)
        self.stamps = {path: _stamp(path) for path in paths.values()}
        if ctx.acquisition_path:
            self.stamps[ctx.acquisition_path] = _stamp(ctx.acquisition_path)
        self.source, _ = gate_source(ctx)
        self.review = contract.read_json(paths["review"]) if ctx.review else None
        fields = pd.read_csv(paths["coordinates"], nrows=0).columns
        score_name = next((name for name in ("layer_value", "chn04/A", "G/A")
                           if name in fields), None)
        columns = ["index", "CD_1", "CD_2", "G_layer", "label"]
        # Preserve exact score endpoints without changing legacy polygon coordinates.
        if score_name:
            columns.append(score_name)
        spots = pd.read_csv(paths["coordinates"], usecols=columns,
                            converters={score_name: float} if self.review and score_name else None)
        if spots["index"].hasnans or not spots["index"].is_unique:
            raise ValueError("Gate coordinates have missing or duplicate spot IDs")
        self.ids = pd.Index(spots["index"])
        self.points = spots[["CD_1", "CD_2"]].to_numpy()
        self.layers = spots.G_layer.to_numpy()
        self.lower = np.array([self.meta["XRANGE"][0], self.meta["YRANGE"][0]])
        self.upper = np.array([self.meta["XRANGE"][1], self.meta["YRANGE"][1]])
        self.rows = {}
        self.xs = {}
        self.outside = {}
        assigned_rows = []
        outside_rows = []
        self.raster_pixels = np.zeros(len(self.ids), dtype=np.int32)
        raster = np.array([self.meta["width_px"], self.meta["height_px"]])
        for info in self.meta["layers"].values():
            layer = int(info["G_layer"])
            rows = np.flatnonzero((self.layers == layer) & (spots.label.to_numpy() != -1))
            if len(rows) != info["n_spots"] or not np.isfinite(self.points[rows]).all():
                raise ValueError(f"Gate raster does not match assigned coordinates for layer {layer + 1}")
            in_view = ((self.points[rows] >= self.lower) & (self.points[rows] <= self.upper)).all(axis=1)
            self.outside[layer] = int((~in_view).sum())
            assigned_rows.append(rows)
            outside_rows.append(rows[~in_view])
            rows = rows[in_view]
            rows = rows[np.argsort(self.points[rows, 0])]
            self.rows[layer] = rows
            self.xs[layer] = self.points[rows, 0]
            normalized = (self.points[rows] - self.lower) / (self.upper - self.lower)
            normalized[:, 1] = 1 - normalized[:, 1]
            pixels = np.clip((normalized * raster).astype(int), 0, raster - 1)
            self.raster_pixels[rows] = pixels[:, 1] * raster[0] + pixels[:, 0]
        self.score = spots[score_name].to_numpy(float) if score_name else None
        self.score_info = None
        if self.review:
            if (len(spots) + self.review["intensity_excluded"]
                    + self.review.get("pure_layer", 0) != self.review["input"]
                    or not spots.label.eq(0).all()):
                raise ValueError("Review points must preserve neutral, pre-fit identities")
            # Intensity exclusions never enter this table. Keep the open band
            # selectable when the reviewer moves either boundary.
            if self.score is None or not np.isfinite(self.score).all():
                raise ValueError("Every review point needs a finite layer score")
            band = self.review["design"]["geometry"]["layer_band"]
            if not np.array_equal(band_layers(self.score, band), self.layers):
                raise ValueError("Stored layers disagree with the original band")
            if (not np.isfinite(self.points).all() or (self.points < self.lower).any()
                    or (self.points > self.upper).any()):
                raise ValueError("Invalid projected colour coordinates")
            gap = np.flatnonzero(self.layers == -1)
            normalized = (self.points[gap] - self.lower) / (self.upper - self.lower)
            normalized[:, 1] = 1 - normalized[:, 1]
            pixels = np.clip((normalized * raster).astype(int), 0, raster - 1)
            self.raster_pixels[gap] = pixels[:, 1] * raster[0] + pixels[:, 0]
            self.score_rows = np.argsort(self.points[:, 0])
            self.score_xs = self.points[self.score_rows, 0]
            self.score_outside = np.empty(0, dtype=int)
            # Limit the histogram viewport only. Outliers enter the last bin.
            high = max(float(np.quantile(self.score, .995)), band[-1] * 1.5)
            counts, edges = np.histogram(np.minimum(self.score, high), bins=96, range=(0, high))
            self.score_info = dict(range=[0, high], cuts=band, band=True,
                                   histogram=counts.tolist(), edges=edges.tolist())
        elif self.score is not None:
            eligible = np.concatenate(assigned_rows)
            values = self.score[eligible]
            cuts = self.meta.get("G_layer_cuts", [])
            if len(cuts) != len(self.rows) - 1:
                medians = [np.median(self.score[self.rows[layer]]) for layer in sorted(self.rows)
                           if len(self.rows[layer])]
                cuts = (np.array(medians[1:]) + np.array(medians[:-1])) / 2
            increasing = np.all(np.diff(cuts) > 0)
            if len(values) and np.isfinite(values).all() and len(cuts) == len(self.rows) - 1 and increasing:
                low, high = float(values.min()), float(values.max())
                if low < high and all(low < cut < high for cut in cuts):
                    counts, edges = np.histogram(values, bins=96, range=(low, high))
                    self.score_info = {"range": [low, high], "cuts": list(map(float, cuts)),
                                       "histogram": counts.tolist(), "edges": edges.tolist()}
                    rows = np.concatenate(list(self.rows.values()))
                    self.score_rows = rows[np.argsort(self.points[rows, 0])]
                    self.score_xs = self.points[self.score_rows, 0]
                    self.score_outside = np.concatenate(outside_rows)
        self.cache = OrderedDict()
        self.cache_size = 0
        self.cache_lock = Lock()
        path = ctx.read_dir / "mapping_gmm.csv"
        self.baseline = None
        self.baseline_sha256 = None
        if load_baseline and not ctx.review and path.is_file():
            self.stamps[path] = _stamp(path)
            self.baseline_sha256 = digest(path)
            baseline = pd.read_csv(path, usecols=["index", "Y", "X", "Gene",
                                                 "Probability", "probe", "G_layer"])
            self.baseline = baseline.set_index("index", verify_integrity=True)
        self.ensure_current()

    def ensure_current(self):
        if any(_stamp(path) != stamp for path, stamp in self.stamps.items()):
            raise ValueError("Run data changed. Reopen the editor to load the current run.")

    def cuts(self, document):
        value = document.get("layer_cuts")
        if value is None:
            return None
        if (self.score_info is None or not isinstance(value, list)
                or len(value) != len(self.score_info["cuts"])
                or any(type(cut) not in {int, float} or not np.isfinite(cut) for cut in value)
                or not np.all(np.diff(value) > 0)):
            raise ValueError("Layer cuts must be finite, ordered and match the number of layers")
        low, high = self.score_info["range"]
        if not self.review and not all(low < cut < high for cut in value):
            raise ValueError("Layer cuts must fall within the recorded score range")
        if self.review and value[0] < 0:
            raise ValueError("Layer band cannot be negative")
        return tuple(value)

    def layer_numbers(self, rows, cuts):
        if cuts is None:
            return self.layers[rows]
        if self.review:
            return band_layers(self.score[rows], cuts)
        return np.searchsorted(cuts, self.score[rows], side="right")

    def layer_rows(self, layer, cuts):
        if cuts is None:
            return self.rows[layer], self.outside[layer]
        rows = self.score_rows[self.layer_numbers(self.score_rows, cuts) == layer]
        outside = np.count_nonzero(self.layer_numbers(self.score_outside, cuts) == layer)
        return rows, int(outside)

    def select(self, layer, vertices, cuts=None):
        key = (layer, cuts, vertices.tobytes())
        with self.cache_lock:
            cached = self.cache.get(key)
            if cached is not None:
                self.cache.move_to_end(key)
                return cached
        starts = vertices.min(axis=0)
        stops = vertices.max(axis=0)
        xs = self.xs[layer] if cuts is None else self.score_xs
        i = np.searchsorted(xs, starts[0])
        j = np.searchsorted(xs, stops[0], side="right")
        rows = self.rows[layer][i:j] if cuts is None else self.score_rows[i:j]
        if cuts is not None:
            rows = rows[self.layer_numbers(rows, cuts) == layer]
        points = self.points[rows]
        inside = rows[(points[:, 1] >= starts[1]) & (points[:, 1] <= stops[1])]
        polygon = Polygon(np.vstack([vertices, vertices[0]]), closed=True)
        selected = inside[polygon.contains_points(self.points[inside], radius=1e-12)]
        # Saved gates are queried repeatedly while another gate is being edited.
        # Bound both the byte cost and the number of zero-hit entries.
        budget = 24 * 1024**2
        if selected.nbytes <= budget:
            selected.setflags(write=False)
            with self.cache_lock:
                if key not in self.cache:
                    self.cache[key] = selected
                    self.cache_size += selected.nbytes
                while self.cache_size > budget or len(self.cache) > 128:
                    _, evicted = self.cache.popitem(last=False)
                    self.cache_size -= evicted.nbytes
        return selected

    def assignments(self, document, *, preview=False):
        self.ensure_current()
        if (not isinstance(document, dict) or document.get("schema") != "prism_gates_v1"
                or document.get("source") != self.source):
            raise ValueError("Gate document does not match the run, its panel or its coordinates")
        mode = document.get("mode", "gates_only")
        if not isinstance(mode, str) or mode not in MODES:
            raise ValueError("Unknown manual review mode")
        if mode != "gates_only" and (self.baseline is None
                                    or document.get("baseline_mapping_sha256") != self.baseline_sha256):
            raise ValueError("The automatic mapping has changed or is unavailable")
        gates = document.get("gates")
        if not isinstance(gates, list) or len(gates) > 128 or (not gates and not preview):
            raise ValueError("Gate document requires between 1 and 128 polygons")
        cuts = self.cuts(document)
        evidence = np.zeros(len(self.ids), dtype=np.int32)
        counts = []
        conflicts = []
        for gate in gates:
            if not isinstance(gate, dict):
                raise ValueError("Every gate must be an object")
            layer, slot = gate.get("layer"), gate.get("probe")
            if (type(layer) is not int or layer not in self.rows or type(slot) is not int
                    or slot not in self.ctx.panel or self.ctx.classes[slot] == "unprinted"):
                raise ValueError("Gate refers to an unknown layer or a non-target slot")
            if self.review and self.review["slot_layers"][str(slot)] != layer:
                raise ValueError("Probe and layer do not match the codebook")
            vertices = polygon_vertices(gate.get("vertices"), self.lower, self.upper)
            selected = self.select(layer, vertices, cuts)
            if mode == "trim":
                selected = selected[self.baseline.probe.reindex(self.ids[selected]).to_numpy() == slot]
            previous = evidence[selected]
            for other in np.unique(previous[(previous != 0) & (previous != slot)]):
                conflicts.append({"layer": layer, "probes": [int(other), slot],
                                  "count": int(np.count_nonzero(previous == other))})
            counts.append({"layer": layer, "probe": slot, "count": len(selected)})
            evidence[selected] = slot
        return evidence, counts, conflicts

    def mapping(self, document, result, *, origin="manual_gate"):
        evidence, counts, conflicts = result
        if conflicts:
            raise ValueError(f"Gates overlap for different targets: {conflicts}")
        if self.review:
            from .review.assignments import complete_mapping
            calls = complete_mapping(self, document, evidence, origin)
            self.ensure_current()
            return calls
        if not evidence.any():
            raise ValueError("No spots matched the drawn gates")
        rows = np.flatnonzero(evidence)
        ids = self.ids[rows]
        mode = document.get("mode", "gates_only")
        positions = pd.read_csv(self.ctx.read_dir / "position.csv", usecols=["index", "Y", "X"])
        selected = positions.set_index("index", verify_integrity=True).reindex(ids)
        if not np.isfinite(selected[["Y", "X"]].to_numpy()).all():
            raise ValueError("Gate data has unknown spot IDs or invalid positions")
        selected["probe"] = evidence[rows]
        selected["Gene"] = selected.probe.map(self.ctx.panel)
        selected["Probability"] = np.nan
        cuts = self.cuts(document)
        selected["G_layer"] = (self.layers[rows] if cuts is None else
                               np.searchsorted(cuts, self.score[rows], side="right"))
        selected["call_source"] = "manual_gate"
        if mode == "gates_only":
            calls = selected
        else:
            exclude = self.baseline.index.isin(ids)
            if mode == "trim":
                for layer in {item["layer"] for item in counts}:
                    touched = {item["probe"] for item in counts if item["layer"] == layer}
                    visible, _ = self.layer_rows(layer, cuts)
                    original = self.baseline.probe.reindex(self.ids[visible])
                    exclude |= self.baseline.index.isin(original.index[original.isin(touched)])
            base = self.baseline.loc[~exclude].copy()
            base["call_source"] = "automatic"
            calls = pd.concat([base, selected])
        self.ensure_current()
        return calls.reset_index()[["index", "Y", "X", "Gene", "Probability",
                                    "probe", "G_layer", "call_source"]]


def apply_gates(ctx, gates_path, output):
    receipt = output.with_suffix(output.suffix + ".receipt.json")
    if output.exists() or receipt.exists():
        raise FileExistsError(output)
    with gates_path.open("rb") as stream:
        encoded = stream.read(MAX_GATE_BYTES + 1)
    if len(encoded) > MAX_GATE_BYTES:
        raise ValueError("Gate document is too large")
    document = json.loads(encoded)
    workspace = GateWorkspace(ctx)
    result = workspace.assignments(document)
    calls = workspace.mapping(document, result)
    _publish_mapping(output, calls, workspace, document, result[1],
                     hashlib.sha256(encoded).hexdigest())


def apply_masks(ctx, bundle: Path, masks: list, output: Path) -> None:
    """Select visible spots from binary masks drawn on an exported layer."""
    from io import BytesIO

    from PIL import Image

    if not 1 <= len(masks) <= 128:
        raise ValueError("Supply between 1 and 128 masks")
    workspace = GateWorkspace(ctx)
    script = (bundle / "manifest.js").read_text(encoding="utf-8").strip()
    prefix = "window.prismGateBundle = "
    if not script.startswith(prefix) or not script.endswith(";"):
        raise ValueError("Expected an exported gate bundle")
    saved = json.loads(script[len(prefix):-1])
    expected = manifest(ctx, workspace.source, workspace.meta)
    if isinstance(saved, dict):
        # Recolouring does not affect the image hashes or the mask coordinate system.
        for key in ("density", "review", "panel_size", "suggestions", "diagnostics", "adjusted_density"):
            saved.pop(key, None)
    if saved != json.loads(json.dumps(expected)):
        raise ValueError("Mask bundle does not match the run")
    layers = expected["layers"]
    by_name = {name: layer for layer, names in layers.items() for name in names}
    evidence = np.zeros(len(workspace.ids), dtype=np.int32)
    counts = []
    size = (workspace.meta["width_px"], workspace.meta["height_px"])
    for name, probe, path in masks:
        if name not in by_name or digest(bundle / name) != workspace.source["images_sha256"][name]:
            raise ValueError("Mask requires an unchanged exported layer image")
        slot = int(probe)
        if slot not in ctx.panel or ctx.classes[slot] == "unprinted":
            raise ValueError("Mask refers to an unknown or unprinted probe")
        layer = by_name[name]
        if workspace.review and workspace.review["slot_layers"][str(slot)] != layer:
            raise ValueError("Mask probe and layer do not match the codebook")
        encoded = Path(path).read_bytes()
        with Image.open(BytesIO(encoded)) as image:
            if (image.format != "PNG" or image.size != size or image.mode not in {"1", "L"}
                    or image.n_frames != 1 or "transparency" in image.info
                    or image.getexif().get(274, 1) != 1):
                raise ValueError(f"Expected one grayscale PNG mask of size {size}")
            pixels = np.asarray(image.convert("L")).ravel()
        if not np.isin(pixels, [0, 255]).all():
            raise ValueError("Mask must contain only black and white pixels")
        rows = workspace.rows[layer]
        selected = rows[pixels[workspace.raster_pixels[rows]] == 255]
        if not len(selected):
            raise ValueError(f"No visible spots matched the mask for probe {slot}")
        if np.any((evidence[selected] != 0) & (evidence[selected] != slot)):
            raise ValueError("Masks overlap for different targets")
        added = int(np.count_nonzero(evidence[selected] == 0))
        evidence[selected] = slot
        counts.append({"layer": layer, "probe": slot, "count": added,
                       "matched_spots": len(selected),
                       "image": name, "mask_sha256": hashlib.sha256(encoded).hexdigest()})
    document = {"mode": "gates_only"}
    calls = workspace.mapping(document, (evidence, counts, []))
    _publish_mapping(output, calls, workspace, document, counts, None)


def _publish_mapping(output, calls, workspace, document, counts, gates_hash):
    receipt = output.with_suffix(output.suffix + ".receipt.json")
    if output.exists() or receipt.exists():
        raise FileExistsError(output)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                            dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            calls.to_csv(stream, index=False)
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        record = {"schema": "prism_manual_receipt_v1", "source": workspace.source,
                  "implementation_sha256": implementation_fingerprint(),
                  "gates_sha256": gates_hash,
                  "mode": document.get("mode", "gates_only"),
                  "baseline_mapping_sha256": document.get("baseline_mapping_sha256"),
                  "mapping_sha256": digest(temporary), "n_output": len(calls),
                  "gate_counts": counts}
        # Same-directory hard link publishes the complete file with no replacement.
        os.link(temporary, output)
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
    finally:
        temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--directory", type=Path, required=True)
    apply = commands.add_parser("apply")
    apply.add_argument("--gates", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    masks = commands.add_parser("apply-masks", help="Import binary PNGs from an offline review")
    masks.add_argument("--bundle", type=Path, required=True)
    masks.add_argument("--mask", nargs=3, action="append", required=True,
                       metavar=("LAYER_IMAGE", "PROBE", "MASK_PNG"))
    masks.add_argument("--output", type=Path, required=True)
    finalize = commands.add_parser("finalize", help="Export a checked mapping and its QC")
    finalize.add_argument("--gates", type=Path, required=True)
    finalize.add_argument("--directory", type=Path, required=True)
    template = commands.add_parser("template", help="Promote a checked gate document")
    template.add_argument("--gates", type=Path, required=True)
    template.add_argument("--output", type=Path, required=True)
    server = commands.add_parser("serve")
    server.add_argument("--port", type=int, default=8764)
    server.add_argument("--origin", help="Exact HTTPS origin of an authenticated reverse proxy")
    args = parser.parse_args(argv)
    ctx = load_context(args.config)
    if args.command == "export":
        export_bundle(ctx, args.directory)
    elif args.command == "apply-masks":
        apply_masks(ctx, args.bundle, args.mask, args.output)
    elif args.command == "finalize":
        from .review.delivery import finalize as finalize_review
        finalize_review(ctx, args.gates, args.directory)
    elif args.command == "template":
        from .review.templates import save_template
        save_template(ctx, args.gates, args.output)
    elif args.command == "apply":
        apply_gates(ctx, args.gates, args.output)
    else:
        from .gating_server import serve
        serve(ctx, args.port, args.origin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

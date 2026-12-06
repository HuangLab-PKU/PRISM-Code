"""Export or apply manual colour-space gates independently of automatic calling."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from matplotlib.path import Path as Polygon
import numpy as np
import pandas as pd
import yaml

from .run_context import load_context


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def gate_source(ctx):
    figures = ctx.read_dir / "figures"
    sidecar = figures / "layer_figures.yaml"
    meta = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    if meta["run_id"] != ctx.run_id:
        raise ValueError("Gate raster belongs to a different run")
    coordinates = ctx.work_dir / "intensity_labeled.csv"
    positions = ctx.read_dir / "position.csv"
    rasters = [f"{view}-layer{int(index)}.png" for index in meta["layers"] for view in (1, 2)]
    source = {
        "run_id": ctx.run_id,
        "profile": ctx.config["profile"],
        "run_config_sha256": digest(ctx.config_path),
        "acquisition_sha256": ctx.acquisition_sha256,
        "coordinates_sha256": digest(coordinates),
        "positions_sha256": digest(positions),
        "panel_sha256": digest(ctx.panel_path),
        "raster_sha256": digest(sidecar),
        "images_sha256": {name: digest(figures / name) for name in rasters},
    }
    return source, meta


def export_bundle(ctx, directory):
    source, meta = gate_source(ctx)
    figures = ctx.read_dir / "figures"
    layers = {}
    for index, info in meta["layers"].items():
        images = [f"{view}-layer{int(index)}.png" for view in (1, 2)]
        layers[int(info["G_layer"])] = images
    directory.mkdir(parents=True, exist_ok=False)
    names = {probe: gene for probe, gene in ctx.panel.items() if ctx.classes[probe] != "unprinted"}
    bundle = {
        "source": source,
        "layers": layers,
        "x_range": meta["XRANGE"],
        "y_range": meta["YRANGE"],
        "panel": names,
        "channels": (ctx.acquisition or {}).get("channels", {}),
    }
    (directory / "manifest.js").write_text(
        "window.prismGateBundle = " + json.dumps(bundle, ensure_ascii=True) + ";\n",
        encoding="utf-8",
    )
    shutil.copyfile(Path(__file__).with_name("gate_editor.html"), directory / "index.html")
    for images in layers.values():
        for image in images:
            shutil.copyfile(figures / image, directory / image)


def apply_gates(ctx, gates_path, output):
    gates = json.loads(gates_path.read_text(encoding="utf-8"))
    source, meta = gate_source(ctx)
    if gates.get("schema") != "prism_gates_v1" or gates.get("source") != source:
        raise ValueError("Gate document does not match the run, its panel or its coordinates")
    if not gates.get("gates"):
        raise ValueError("Gate document contains no polygons")
    spots = pd.read_csv(ctx.work_dir / "intensity_labeled.csv",
                        usecols=["index", "CD_1", "CD_2", "G_layer"])
    positions = pd.read_csv(ctx.read_dir / "position.csv", usecols=["index", "Y", "X"])
    if not spots["index"].is_unique or not spots["index"].isin(positions["index"]).all():
        raise ValueError("Gate data has duplicate or unknown spot IDs")
    points = spots[["CD_1", "CD_2"]].to_numpy()
    spot_layers = spots.G_layer.to_numpy()
    assignments = np.zeros(len(spots), dtype=int)
    layers = {int(row["G_layer"]) for row in meta["layers"].values()}
    lower = np.array([meta["XRANGE"][0], meta["YRANGE"][0]])
    upper = np.array([meta["XRANGE"][1], meta["YRANGE"][1]])
    for gate in gates["gates"]:
        layer, slot = gate["layer"], gate["probe"]
        if layer not in layers or slot not in ctx.panel or ctx.classes[slot] == "unprinted":
            raise ValueError("Gate refers to an unknown layer or a non-target slot")
        vertices = np.asarray(gate["vertices"], dtype=float)
        if (vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3
                or not np.isfinite(vertices).all() or np.any(vertices < lower)
                or np.any(vertices > upper)):
            raise ValueError("Gate must contain at least three finite vertices inside the raster")
        x, y = vertices.T
        if np.isclose(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)), 0, atol=1e-14):
            raise ValueError("Gate polygon has zero area")
        rows = np.flatnonzero(spot_layers == layer)
        polygon = Polygon(np.vstack([vertices, vertices[0]]), closed=True)
        selected = rows[polygon.contains_points(points[rows])]
        existing = assignments[selected]
        if np.any((existing != 0) & (existing != slot)):
            raise ValueError("Polygons for different targets overlap on one or more spots")
        assignments[selected] = slot
    retained = assignments > 0
    calls = spots.loc[retained, ["index", "G_layer"]].copy()
    calls["probe"] = assignments[retained]
    calls["Gene"] = calls.probe.map(ctx.panel)
    calls["Probability"] = np.nan
    calls = calls.merge(positions, on="index", validate="one_to_one")
    cols = ["index", "Y", "X", "Gene", "Probability", "probe", "G_layer"]
    with output.open("x", encoding="utf-8", newline="") as stream:
        calls[cols].to_csv(stream, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--directory", type=Path, required=True)
    apply = commands.add_parser("apply")
    apply.add_argument("--gates", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    ctx = load_context(args.config)
    if args.command == "export":
        export_bundle(ctx, args.directory)
    else:
        apply_gates(ctx, args.gates, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

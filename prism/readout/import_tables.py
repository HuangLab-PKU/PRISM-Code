"""Normalize an explicitly described legacy intensity table once per run."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from prism.channels import PRISM_CHANNELS, read_intensity_csv
from prism.qc import generate_readout_qc


def _source_receipt(paths):
    receipt = {}
    for name, path in paths.items():
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Import source changed during hashing: {name}")
        receipt[name] = {"sha256": digest.hexdigest(), "size": after.st_size,
                         "mtime_ns": after.st_mtime_ns}
    return receipt


def import_readout(ctx):
    """Publish canonical tables without modifying source data or guessing channels."""
    config = ctx.config["readout_import"]
    if config.get("intensity_state") != "raw":
        raise ValueError("readout_import.intensity_state must explicitly be raw")
    sources = config["channels"]
    if not isinstance(sources, dict) or set(sources) != set(PRISM_CHANNELS):
        raise ValueError(f"readout_import.channels must explicitly map {PRISM_CHANNELS}")
    names = [sources[dye] for dye in PRISM_CHANNELS]
    id_column = config.get("index_column", "index")
    if len(set(names + [id_column, "Y", "X"])) != len(names) + 3:
        raise ValueError("Intensity, identity and coordinate columns must be distinct")
    if any(name.casefold().startswith(("scaled_", "corrected_", "corr_"))
           or "/" in name for name in names):
        raise ValueError("Readout import requires raw intensity columns")
    intensity_path = ctx.resolve(config["intensity"])
    paths = {"intensity": intensity_path}
    position_id = config.get("position_index_column", id_column)
    if "positions" in config:
        if position_id in {"Y", "X"}:
            raise ValueError("Position identity column must be distinct from coordinates")
        paths["positions"] = ctx.resolve(config["positions"])
    source_receipt = _source_receipt(paths)
    raw = read_intensity_csv(intensity_path)
    ids = raw[id_column]
    if ids.isna().any() or not ids.is_unique or not pd.api.types.is_integer_dtype(ids):
        raise ValueError("Readout import requires unique integer spot IDs")
    intensity = raw[names].rename(columns=dict(zip(names, PRISM_CHANNELS)))
    intensity.insert(0, "index", ids)
    if "positions" in config:
        coords = read_intensity_csv(paths["positions"])
        position_ids = coords[position_id]
        if (not pd.api.types.is_integer_dtype(position_ids)
                or not np.array_equal(ids, position_ids)):
            raise ValueError("Imported positions and intensities must have identical ordered IDs")
    else:
        coords = raw
    position = coords[["Y", "X"]].copy()
    position.insert(0, "index", ids)
    if not len(position) or not np.isfinite(position[["Y", "X"]].to_numpy(float)).all():
        raise ValueError("Imported spot coordinates must be nonempty and finite")
    values = intensity[list(PRISM_CHANNELS)].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Imported raw intensities must be finite and nonnegative")
    ctx.read_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".readout_import_", dir=ctx.read_dir) as staging:
        tmp = Path(staging)
        position.to_csv(tmp / "position.csv", index=False)
        intensity.to_csv(tmp / "intensity.csv", index=False)
        (tmp / "readout_params.yaml").write_text(yaml.safe_dump({
            "RUN_ID": ctx.run_id, "CHANNELS": list(PRISM_CHANNELS),
            "n_spots": len(intensity), "intensity_state": "raw",
            "intensity_state_basis": "operator_declaration",
            "source_columns": sources, "source_index_column": id_column,
            "source_files": source_receipt,
        }), encoding="utf-8")
        generate_readout_qc(intensity, position, tmp, ctx.run_id, list(PRISM_CHANNELS))
        for name, path in paths.items():
            stat = path.stat()
            expected = source_receipt[name]
            if (stat.st_size, stat.st_mtime_ns) != (expected["size"], expected["mtime_ns"]):
                raise ValueError(f"Import source changed before publication: {name}")
        outputs = sorted(tmp.iterdir(), key=lambda path: path.name == "readout_params.yaml")
        if any((ctx.read_dir / path.name).exists() for path in outputs):
            raise FileExistsError("Readout import will not replace existing output")
        for path in outputs:
            path.replace(ctx.read_dir / path.name)

"""Normalize an explicitly described legacy intensity table once per run."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from prism.channels import PRISM_CHANNELS, read_intensity_csv
from prism.qc import generate_readout_qc


def import_readout(ctx):
    """Publish canonical tables without modifying source data or guessing channels."""
    config = ctx.config["readout_import"]
    if ctx.config["schema"] == "prism_run_v2" and config.get("intensity_state") != "raw":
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
    raw = read_intensity_csv(intensity_path)
    ids = raw[id_column]
    if ids.isna().any() or not ids.is_unique or not pd.api.types.is_integer_dtype(ids):
        raise ValueError("Readout import requires unique integer spot IDs")
    intensity = raw[names].rename(columns=dict(zip(names, PRISM_CHANNELS)))
    intensity.insert(0, "index", ids)
    if "positions" in config:
        position_path = ctx.resolve(config["positions"])
        coords = pd.read_csv(position_path)
        position_ids = coords[config.get("position_index_column", id_column)]
        if not np.array_equal(ids, position_ids):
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
    with TemporaryDirectory(prefix=".readout_import_", dir=ctx.read_dir) as staging:
        tmp = Path(staging)
        position.to_csv(tmp / "position.csv", index=False)
        intensity.to_csv(tmp / "intensity.csv", index=False)
        (tmp / "readout_params.yaml").write_text(yaml.safe_dump({
            "RUN_ID": ctx.run_id, "CHANNELS": list(PRISM_CHANNELS),
            "n_spots": len(intensity), "intensity_state": "raw",
            "source_columns": sources, "source_index_column": id_column,
        }), encoding="utf-8")
        generate_readout_qc(intensity, position, tmp, ctx.run_id, list(PRISM_CHANNELS))
        for path in tmp.iterdir():
            path.replace(ctx.read_dir / path.name)

"""Generate a small synthetic PRISM46 import in a new directory."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from prism.gene_calling.prism46.codebook import PROBE_GRADES


def create_demo(directory: Path) -> None:
    """Write example inputs only. Never reuse an existing run directory."""
    directory.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(0)
    grades = np.repeat(list(PROBE_GRADES.values()), 400, axis=0)
    n = len(grades)
    r, y, layer, b = (grades * rng.normal(1, 0.06, (n, 1)) *
                      [1000, 1000, 2500, 1000] + 40).T
    # Simulate the optical effects used by the PRISM46 regression fixture.
    total = r + y + b
    g = layer * np.exp(-0.6 * y / total)
    blue = b * np.exp(-0.15 * layer / total) + 0.25 * g
    values = np.vstack((np.column_stack((y, blue, r, g)), rng.uniform(5, 90, (3000, 4))))
    names = {"chn01": "Ye", "chn02": "B", "chn03": "R", "chn04": "G"}
    raw = pd.DataFrame(values, columns=list(names.values()))
    raw.index.name = "index"
    raw.to_csv(directory / "intensity.csv")
    positions = pd.DataFrame(
        rng.integers(0, 4000, (len(raw), 2)), columns=["Y", "X"], index=raw.index
    )
    positions.to_csv(directory / "position.csv")
    panel = [
        (i, "-", "unprinted") if i in (2, 10, 12) else (i, f"Target{i}", "RNA")
        for i in PROBE_GRADES
    ]
    pd.DataFrame(panel, columns=["probe", "gene", "class"]).to_csv(
        directory / "panel.csv", index=False
    )
    acquisition = {
        "schema": "prism_acquisition_v1",
        "id": "synthetic",
        "instrument": {"model": "simulation"},
        "optical_setup": "synthetic",
        "calibration_id": "prism46_exp20_optics_v1",
        "channels": {
            key: {"fluorophore": value, "light_source": "unknown", "filters": {}}
            for key, value in names.items()
        },
    }
    run = {
        "schema": "prism_run_v2",
        "profile": "prism46_v1",
        "run_id": "DEMO",
        "base_dir": ".",
        "panel": "panel.csv",
        "acquisition_profile": "acquisition.yaml",
        "readout_import": {
            "intensity": "intensity.csv",
            "positions": "position.csv",
            "index_column": "index",
            "intensity_state": "raw",
            "channels": names,
        },
        "calling": {"confidence_threshold": 0.8},
    }
    for filename, config in (("acquisition.yaml", acquisition), ("run.yaml", run)):
        (directory / filename).write_text(yaml.safe_dump(config), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory for demo inputs")
    create_demo(parser.parse_args().directory)

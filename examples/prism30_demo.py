"""Generate a portable PRISM30 example using the repository codebook."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import yaml

from prism.channels import PRISM_CHANNELS
from prism.run_context import DEFAULT_PROFILE, PROFILES


def create_demo(directory: Path) -> None:
    """Create raw tables, panel, codebook and configuration in a fresh directory."""
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1] / "configs/codebooks/prism30.csv"
    copyfile(source, directory / "codebook.csv")
    words = pd.read_csv(directory / "codebook.csv")
    rng = np.random.default_rng(30)
    grades = words[list(PRISM_CHANNELS)].to_numpy().repeat(200, axis=0)
    n = len(grades)
    values = grades * rng.uniform(550, 900, (n, 1)) + rng.uniform(0, 95, grades.shape)
    names = dict(zip(PRISM_CHANNELS, ("Ye", "B", "R", "G")))
    raw = pd.DataFrame(values, columns=list(names.values()))
    raw.index.name = "index"
    raw.to_csv(directory / "intensity.csv")
    positions = pd.DataFrame(
        rng.integers(0, 4000, (n, 2)), columns=["Y", "X"], index=raw.index
    )
    positions.to_csv(directory / "position.csv")
    panel = pd.DataFrame({"probe": words.index + 1, "gene": words.gene, "class": "RNA"})
    panel.to_csv(directory / "panel.csv", index=False)
    acquisition = {
        "schema": "prism_acquisition_v1",
        "id": "synthetic",
        "instrument": {"model": "simulation"},
        "optical_setup": "synthetic",
        "calibration_id": PROFILES[DEFAULT_PROFILE].calibration_id,
        "channels": {
            key: {"fluorophore": value, "light_source": "unknown", "filters": {}}
            for key, value in names.items()
        },
    }
    run = {
        "schema": "prism_run_v2",
        "profile": DEFAULT_PROFILE,
        "run_id": "DEMO",
        "base_dir": ".",
        "panel": "panel.csv",
        "codebook": "codebook.csv",
        "acquisition_profile": "acquisition.yaml",
        "readout_import": {
            "intensity": "intensity.csv",
            "positions": "position.csv",
            "intensity_state": "raw",
            "index_column": "index",
            "channels": names,
        },
    }
    for filename, config in (("acquisition.yaml", acquisition), ("run.yaml", run)):
        (directory / filename).write_text(yaml.safe_dump(config), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create_demo(parser.parse_args().directory)

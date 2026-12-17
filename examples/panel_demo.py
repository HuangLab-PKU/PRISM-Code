"""Generate a synthetic review fixture from a published PRISM codebook."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import yaml

from prism.channels import PRISM_CHANNELS
from prism.codebooks import DESIGNS


def create_demo(directory: Path, size: int = 30) -> None:
    """Create raw tables, panel, codebook and configuration in a fresh directory."""
    spec = DESIGNS[size]
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1] / f"configs/codebooks/prism{size}.csv"
    copyfile(source, directory / "codebook.csv")
    words = pd.read_csv(directory / "codebook.csv")
    rng = np.random.default_rng(size)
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
        "calibration_id": spec.calibration_id,
        "channels": {
            key: {"fluorophore": value, "light_source": "unknown", "filters": {}}
            for key, value in names.items()
        },
    }
    run = {
        "schema": "prism_run_v2",
        "profile": spec.review_profile,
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
    if spec.layers == 3:
        # Synthetic signals scale linearly with the integer colour and layer grades.
        run["calling"] = {"layer_band": [x / spec.colour_sum for x in (.4, .6, 1.4, 1.6)]}
    if spec.pure:
        acquisition["calibration"] = {
            "pure_layer_min": 500, "pure_layer_ratio": 1.0,
            "unmixing": np.eye(4).tolist(),
        }
    for filename, config in (("acquisition.yaml", acquisition), ("run.yaml", run)):
        (directory / filename).write_text(yaml.safe_dump(config), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--size", type=int, choices=DESIGNS, default=30)
    args = parser.parse_args()
    create_demo(args.directory, args.size)


if __name__ == "__main__":
    main()

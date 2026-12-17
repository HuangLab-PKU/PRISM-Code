"""Exercise the public quick start against the installed package."""

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
from PIL import Image
import pytest

from prism.pipeline import main


def test_prism46_demo(tmp_path: Path) -> None:
    demo = tmp_path / "demo"
    command = [sys.executable, "-m", "examples.prism46_demo", str(demo)]
    subprocess.run(command, check=True)
    config = demo / "run.yaml"
    original = config.read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(command, check=True, capture_output=True)
    assert config.read_bytes() == original
    assert main(["--config", str(config), "--run-id", "DEMO", "--audit"]) == 0
    output = demo / "DEMO_processed" / "readout"
    validation = json.loads((output / "validation.json").read_text())
    assert validation["detected_spots"] == 21400
    calls = pd.read_csv(output / "mapping_gmm.csv")
    assert validation["called_spots"] == len(calls) > 0
    assert calls["index"].is_unique
    figures = list(output.rglob("*-layer*.png"))
    assert len(figures) == 6
    for path in figures:
        with Image.open(path) as figure:
            assert figure.size == (800, 700)

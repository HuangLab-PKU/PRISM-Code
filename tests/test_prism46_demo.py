"""Exercise the public quick start against the installed package."""

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
from PIL import Image
import pytest

from prism.gating import GateWorkspace, apply_masks, export_bundle
from prism.pipeline import main
from prism.run_context import load_context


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

    # A saved offline review and the hosted editor must use the same visible rows.
    ctx = load_context(config)
    workspace = GateWorkspace(ctx)
    bundle = tmp_path / "review"
    export_bundle(ctx, bundle)
    assert set(workspace.rows) == {0, 1, 2}
    for layer, rows in workspace.rows.items():
        assert len(rows)
        mask = tmp_path / f"mask_{layer}.png"
        pixel = int(workspace.raster_pixels[rows[0]])
        image = Image.new("L", (800, 700))
        image.putpixel((pixel % 800, pixel // 800), 255)
        image.save(mask)
        manual = tmp_path / f"manual_{layer}.csv"
        apply_masks(ctx, bundle, [(f"2-layer{layer + 1}.png", "1", mask)], manual)
        selected = rows[workspace.raster_pixels[rows] == pixel]
        assert set(pd.read_csv(manual)["index"]) == set(workspace.ids[selected])

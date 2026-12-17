"""Run the documented quick start and check required figures and recovery."""

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from prism.gating import GateWorkspace
from prism.pipeline import main, validate
from prism.run_context import load_context


def test_default_demo(tmp_path: Path) -> None:
    demo = tmp_path / "demo"
    subprocess.run([sys.executable, "-m", "examples.prism30_demo", str(demo)], check=True)
    config = demo / "run.yaml"
    recipe = yaml.safe_load(config.read_text())
    assert recipe.pop("profile") == "prism30_review_v1"
    config.write_text(yaml.safe_dump(recipe))
    ctx = load_context(config)
    assert ctx.profile.slots == 30
    args = ["--config", str(config), "--run-id", "DEMO"]
    assert main(args) == 0
    result = json.loads((ctx.read_dir / "validation.json").read_text())
    assert result["profile"] == "prism30_review_v1"
    assert result["status"] == "AWAITING_REVIEW"
    assert result["called_spots"] == result["detected_spots"] == 6000
    expected = {
        "hist_raw", "hist_intensity", "hist_chn", "hist_chn_layer",
        "ColorSpace_3view", "ColorSpace_gates", "ColorSpace_rejected",
        "gene_distribution", "spatial_genes",
        "1-layer1", "1-layer2", "2-layer1", "2-layer2",
    }
    assert set(result["figures"]) == {f"figures/{name}.png" for name in expected}
    assert set(GateWorkspace(ctx).rows) == {0, 1}
    assert main(args + ["--resume"]) == 0
    target = ctx.read_dir / "figures/ColorSpace_3view.png"
    target.unlink()
    with pytest.raises(FileNotFoundError):
        main(args + ["--resume"])
    target.write_bytes(b"invalid PNG")
    with pytest.raises(OSError):
        validate(ctx)


def test_profile_must_match_design(tmp_path: Path) -> None:
    config = tmp_path / "run.yaml"
    recipe = {"schema": "prism_run_v1", "panel": "panel.csv", "run_id": "DEMO",
              "base_dir": "."}
    pd.DataFrame({"probe": range(1, 32), "gene": "Test", "class": "RNA"}).to_csv(
        tmp_path / "panel.csv", index=False
    )
    config.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="each PRISM30 slot"):
        load_context(config)
    pd.DataFrame({"probe": range(1, 31), "gene": "Test", "class": "RNA"}).to_csv(
        tmp_path / "panel.csv", index=False
    )
    with pytest.raises(ValueError, match="Declare codebook"):
        main(["--config", str(config)])
    assert not (tmp_path / "DEMO_processed").exists()
    for value in (None, "", "unknown"):
        config.write_text(yaml.safe_dump(dict(recipe, profile=value)))
        with pytest.raises(ValueError, match="supported profile"):
            load_context(config)

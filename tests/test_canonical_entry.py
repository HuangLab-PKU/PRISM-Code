"""Normal entrypoint contracts for explicit channel ingress and codebook profiles."""

import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from prism.acquisition import colorize_plane
from prism.channels import PRISM_CHANNELS
from prism.gating import apply_gates, export_bundle, gate_source
from prism.pipeline import main
from prism.run_context import load_context


CHANNEL_MAP = dict(zip(PRISM_CHANNELS, ("Ye", "B", "R", "G")))
REPO = Path(__file__).resolve().parents[1]


def prepare(tmp_path, size):
    profile = f"prism{size}_codebook_v1"
    calibration_id = "prism30_raw_identity_v1" if size == 30 else "prism64_run_calibrated_v1"
    acquisition = {
        "schema": "prism_acquisition_v1", "id": "synthetic_fixture",
        "instrument": {"model": "Fixture"}, "optical_setup": "Synthetic",
        "channels": {
            name: {"fluorophore": "unknown", "light_source": "unknown", "filters": {},
                   "display_rgb": [21, 140, 41]}
            for name in PRISM_CHANNELS
        },
        "calibration_id": calibration_id,
        "calibration": {"unmixing": np.eye(4).tolist(),
                        "pure_layer_min": 1500, "pure_layer_ratio": 4.0},
    }
    (tmp_path / "acquisition.yaml").write_text(yaml.safe_dump(acquisition))
    if size == 30:
        codebook = pd.read_csv(REPO / "configs/codebooks/prism30.csv")
    else:
        words = [(*colour, layer) for layer in range(3)
                 for colour in itertools.product(range(6), repeat=3) if sum(colour) == 5]
        codebook = pd.DataFrame(words + [(0, 0, 0, 2)], columns=PRISM_CHANNELS)
        codebook.insert(0, "gene", [f"PRISM_{slot:02d}" for slot in range(1, size + 1)])
    codebook.to_csv(tmp_path / "codes.csv", index=False)
    pd.DataFrame({
        "probe": range(1, size + 1), "gene": codebook.gene, "class": "RNA",
    }).to_csv(tmp_path / "panel.csv", index=False)
    rng = np.random.default_rng(61)
    base = codebook[list(PRISM_CHANNELS)].to_numpy().repeat(35, axis=0)
    values = base * rng.uniform(640, 760, (len(base), 1)) + rng.uniform(1, 30, base.shape)
    if size == 64:
        values[-35:, -1] += 310
    raw = pd.DataFrame(values, columns=[CHANNEL_MAP[chn] for chn in PRISM_CHANNELS])
    raw["spot"] = np.arange(len(raw)) + 9
    raw["Y"], raw["X"] = np.arange(len(raw)) * .2, np.arange(len(raw)) * .4
    raw["Scaled_R"] = raw.R * 9
    raw[["spot", "B", "R", "X", "Scaled_R", "G", "Y", "Ye"]].to_csv(
        tmp_path / "raw.csv", index=False,
    )
    config = {
        "schema": "prism_run_v2", "profile": profile, "run_id": "FIXTURE",
        "base_dir": ".", "panel": "panel.csv", "codebook": "codes.csv",
        "acquisition_profile": "acquisition.yaml",
        "readout_import": {"intensity": "raw.csv", "index_column": "spot",
                           "channels": CHANNEL_MAP, "intensity_state": "raw"},
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, raw, config


@pytest.mark.parametrize("size", [30, 64])
def test_codebook_normal_entry_and_metadata(tmp_path, size):
    config, raw, _ = prepare(tmp_path, size)
    assert main(["--config", str(config), "--audit"]) == 0
    ctx = load_context(config)
    assert list(pd.read_csv(ctx.read_dir / "intensity.csv")) == ["index", *PRISM_CHANNELS]
    np.testing.assert_allclose(pd.read_csv(ctx.read_dir / "intensity.csv").chn03, raw.R)
    manifest = json.loads((ctx.read_dir / "channel_manifest.json").read_text())
    assert manifest["color_axes"] == list(PRISM_CHANNELS[:3])
    assert manifest["layer_axis"] == "chn04"
    assert len(manifest["acquisition_sha256"]) == 64
    np.testing.assert_array_equal(
        colorize_plane([0, 10], manifest["acquisition"], "chn01", (0, 10)),
        [[0, 0, 0], [21, 140, 41]],
    )
    result = pd.read_csv(ctx.read_dir / "mapping_gmm.csv")
    assert len(result) == len(raw)
    assert not (ctx.read_dir / "spots_called.csv").exists()
    if size == 64:
        special = result[result.probe == 64]
        assert len(special) == 35 and special.Probability.isna().all()


def test_ingress_rejects_transformed_channel_without_touching_source(tmp_path):
    config_path, _, config = prepare(tmp_path, 30)
    config["readout_import"]["channels"] = {**CHANNEL_MAP, "chn03": "Scaled_R"}
    config_path.write_text(yaml.safe_dump(config))
    raw_file = tmp_path / "raw.csv"
    old = raw_file.read_bytes()
    with pytest.raises(ValueError, match="requires raw"):
        main(["--config", str(config_path), "--stage", "readout"])
    assert raw_file.read_bytes() == old
    assert not (load_context(config_path).read_dir / "intensity.csv").exists()


def test_default_run_rejects_changed_predecessor_output(tmp_path):
    config, _, _ = prepare(tmp_path, 30)
    main(["--config", str(config), "--stage", "readout"])
    ctx = load_context(config)
    with (ctx.read_dir / "intensity.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="predecessor readout.*drift"):
        main(["--config", str(config), "--stage", "gmm"])


def test_prism30_rejects_duplicate_codewords_before_fit(tmp_path):
    config, _, _ = prepare(tmp_path, 30)
    codebook = pd.read_csv(tmp_path / "codes.csv")
    codebook.loc[1, list(PRISM_CHANNELS)] = codebook.loc[0, list(PRISM_CHANNELS)]
    codebook.to_csv(tmp_path / "codes.csv", index=False)
    main(["--config", str(config), "--stage", "readout"])
    with pytest.raises(ValueError, match="distinct, valid integer grade words"):
        main(["--config", str(config), "--stage", "gmm"])


def test_gmm_cli_when_optional_imports_are_blocked(tmp_path):
    config, _, _ = prepare(tmp_path, 30)
    check = """
import importlib.abc
import sys
class NoOptionalDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'postcode', 'pyro', 'torch'}:
            raise ModuleNotFoundError('fixture blocks optional packages', name=fullname)
sys.meta_path.insert(0, NoOptionalDependencies())
from prism.pipeline import main
from prism.gene_calling.pipeline import SignalClassificationPipeline
assert main(['--config', sys.argv[1]]) == 0
try:
    SignalClassificationPipeline(config={'classification': {'method': 'postcode'}})
except ImportError as error:
    assert 'HuangLab PoSTcode' in str(error)
else:
    raise AssertionError('Expected optional dependency error')
"""
    subprocess.run([sys.executable, "-B", "-s", "-c", check, str(config)],
                   cwd=REPO, check=True, timeout=90)


def test_manual_round_trip_and_drift(tmp_path):
    config, _, _ = prepare(tmp_path, 30)
    main(["--config", str(config), "--stage", "readout"])
    main(["--config", str(config), "--stage", "gmm"])
    ctx = load_context(config)
    export_bundle(ctx, tmp_path / "editor")
    assert (tmp_path / "editor/index.html").is_file()
    assert not (ctx.read_dir / "mapping_gmm.csv").exists()
    source, _ = gate_source(ctx)
    gate = {"layer": 0, "probe": 1, "vertices": [[-.75, -.55], [.75, -.55], [.75, .75], [-.75, .75]]}
    path = tmp_path / "gates.json"
    path.write_text(json.dumps({"schema": "prism_gates_v1", "source": source, "gates": [gate]}))
    mapping = ctx.read_dir / "mapping_manual.csv"
    apply_gates(ctx, path, mapping)
    calls = pd.read_csv(mapping)
    assert set(calls.Gene) == {"PRISM_01"} and calls.Probability.isna().all()
    with pytest.raises(FileExistsError):
        apply_gates(ctx, path, mapping)
    path.write_text(json.dumps({"schema": "prism_gates_v1", "source": source,
                               "gates": [gate, {**gate, "probe": 2}]}))
    with pytest.raises(ValueError, match="overlap"):
        apply_gates(ctx, path, tmp_path / "overlap.csv")
    with ctx.panel_path.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="does not match"):
        apply_gates(ctx, path, tmp_path / "changed.csv")

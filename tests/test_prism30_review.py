"""Regression contracts for selective PRISM30 calls and transferable review."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from examples.prism30_demo import create_demo
from prism.gating import GateWorkspace, apply_gates, export_bundle
from prism.pipeline import main
from prism.review.geometry import Settings, band_layers, prepare_points
from prism.review.templates import save_template
from prism.run_context import load_context


def configure(path, **changes):
    cfg = yaml.safe_load(path.read_text())
    cfg.update(changes)
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_physical_preparation_uses_closed_edges_and_open_gap():
    frame = pd.DataFrame({
        "index": [9, 4, 2, 1, 8, 7, 6],
        "chn01": [100, 100, 100, 0, 10, 201, 0],
        "chn02": [1, 1.5, 2, 0, 0, 0, 110],
        "chn03": [0] * 7, "chn04": [4, 6, 8, 100, 0, 0, 40],
    })
    settings = Settings.parse({"blue_from_g": .25, "gains": [1, 1, 1, 2.5],
                               "min_total": 110, "max_colour": 200, "layer_band": [.1, .2]})
    result = prepare_points(frame, settings)
    assert result["index"].tolist() == [9, 4, 2, 6]
    assert result.G_layer.tolist() == [0, -1, 1, 1]
    assert frame.chn02.iloc[-1] == 110
    assert result.chn02.iloc[-1] == 100
    assert result.CD_1.iloc[-1] == pytest.approx(1 / np.sqrt(2))
    assert band_layers(np.array([0, .01, .1]), (0, .1)).tolist() == [0, -1, 1]


@pytest.mark.parametrize("params", [
    {"layer_band": [1, 1]}, {"gains": [1, 2, 3, 0]}, {"gains": [1]},
    {"blue_from_g": -1}, {"min_total": float("nan")}, {"max_colour": False},
    {"min_spots": 0}, {"posterior": 1.1}, {"typo": 1},
])
def test_reject_bad_calibration(params):
    with pytest.raises(ValueError):
        Settings.parse(params)


def test_manual_without_fit_and_gap_reentry(tmp_path, monkeypatch):
    from prism.gene_calling.anchored import AnchoredMixture

    def forbidden(*args, **kwargs):
        pytest.fail("Manual preparation invoked mixture fitting")

    monkeypatch.setattr(AnchoredMixture, "fit", forbidden)
    root = tmp_path / "manual"
    create_demo(root)
    cfg = configure(root / "run.yaml", mode="manual")
    raw = pd.read_csv(root / "intensity.csv")
    raw.iloc[0, 1:] = [0, 0, 1000, 120]
    raw.iloc[1, 1:] = 0
    raw.to_csv(root / "intensity.csv", index=False)
    assert main(["--config", str(cfg), "--audit"]) == 0
    ctx = load_context(cfg)
    ws = GateWorkspace(ctx)
    assert ws.score_info["band"] and ws.layers[0] == -1
    assert not list(ctx.read_dir.glob("mapping*.csv"))
    assert not (ctx.read_dir / "suggestions.json").exists()
    assert json.loads((ctx.read_dir / "validation.json").read_text())["status"] == "AWAITING_GATES"
    gate = {"layer": 0, "probe": 1, "vertices": [[-.1, .55], [.1, .55], [0, .79]]}
    doc = {"source": ws.source, "schema": "prism_gates_v1", "gates": [gate]}
    before = ws.mapping(doc, ws.assignments(doc)).set_index("index")
    assert before.loc[0, "call_source"] == "layer_gap"
    assert before.loc[1, "call_source"] == "intensity"
    assert (before.loc[[0, 1], "Gene"] == "Other").all()
    doc["layer_cuts"] = [.13, .17]
    after = ws.mapping(doc, ws.assignments(doc)).set_index("index")
    assert after.loc[0, "probe"] == 1 and after.loc[1, "probe"] == 0
    assert after.index.is_unique and len(after) == len(raw)
    with pytest.raises(ValueError, match="layer"):
        ws.assignments({**doc, "gates": [{**gate, "layer": 1}]})
    with pytest.raises(ValueError, match="Layer cuts"):
        ws.assignments({**doc, "layer_cuts": [.12]})
    with pytest.raises(ValueError, match="Layer cuts"):
        ws.assignments({**doc, "layer_cuts": [.2, .1]})
    from prism.review.delivery import finalize

    gates = tmp_path / "reviewed.json"
    gates.write_text(json.dumps(doc))
    destination = tmp_path / "delivery"
    finalize(ctx, gates, destination)
    delivered = pd.read_csv(destination / "mapping_manual.csv").set_index("index")
    # CSV carries integer values but not the producer's integer storage widths.
    pd.testing.assert_frame_equal(delivered, after, check_dtype=False, check_exact=True)
    assert (destination / "gene_calling_qc.png").is_file()
    receipt = json.loads((destination / "validation.json").read_text())
    assert receipt["counts"]["n_calls_total"] == after.probe.gt(0).sum()
    with pytest.raises(FileExistsError):
        finalize(ctx, gates, destination)
    with (root / "codebook.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="codebook"):
        GateWorkspace(ctx)


def test_automatic_abstains_and_replays_without_overwrite(tmp_path):
    root = tmp_path / "auto"
    create_demo(root)
    panel = pd.read_csv(root / "panel.csv")
    panel.loc[panel.probe == 5, ["gene", "class"]] = ["-", "unprinted"]
    panel.to_csv(root / "panel.csv", index=False)
    raw = pd.read_csv(root / "intensity.csv")
    # Remove one physical cluster and introduce one isolated off-grid spot.
    raw.loc[raw["index"].between(200, 399), ["Ye", "B", "R", "G"]] = 0
    raw.loc[0, ["Ye", "B", "R", "G"]] = [1, 0, 3, 0]
    raw.to_csv(root / "intensity.csv", index=False)
    path = configure(root / "run.yaml", mode="automatic")
    main(["--config", str(path), "--audit"])
    ctx = load_context(path)
    rd = ctx.read_dir
    valid = json.loads((rd / "validation.json").read_text())
    assert valid["status"] == "AUTOMATIC_COMPLETE"
    assert valid["other"] >= 400 and valid["called_spots"] > 5000
    calls = pd.read_csv(rd / "mapping_automatic.csv")
    assert not calls.probe.isin([2, 5]).any()
    assert calls.probe.iloc[0] == 0
    assert calls.Probability.isna().all()
    replay = root / "checked.csv"
    apply_gates(ctx, rd / "suggestions.json", replay)
    assert pd.read_csv(replay).probe.equals(calls.probe)
    with pytest.raises(FileExistsError):
        apply_gates(ctx, rd / "suggestions.json", replay)


def test_transfer_rebinds_a_new_source(tmp_path):
    root = tmp_path / "ref"
    create_demo(root)
    path = root / "run.yaml"
    main(["--config", str(path)])
    ctx = load_context(path)
    template = tmp_path / "template.json"
    src = ctx.read_dir / "suggestions.json"
    checked = json.loads(src.read_text())
    checked["layer_cuts"] = [.08, .16]
    src = root / "checked.json"
    src.write_text(json.dumps(checked))
    save_template(ctx, src, template)
    with pytest.raises(FileExistsError):
        save_template(ctx, src, template)
    other = tmp_path / "new"
    create_demo(other)
    cfg = configure(other / "run.yaml", template=str(template), run_id="NEXT")
    main(["--config", str(cfg), "--audit"])
    dst = load_context(cfg)
    ws = GateWorkspace(dst)
    with pytest.raises(ValueError, match="does not match"):
        ws.assignments(json.loads(src.read_text()))
    suggested = json.loads((dst.read_dir / "suggestions.json").read_text())
    assert suggested["source"]["run_id"] == "NEXT" and len(suggested["gates"]) == 30
    from prism.review.templates import transfer

    invalid = json.loads(template.read_text())
    invalid["design"]["geometry"]["gains"][0] = 2
    with pytest.raises(ValueError, match="same panel"):
        transfer(ws, invalid, Settings())
    export_bundle(dst, tmp_path / "review")
    body = (tmp_path / "review/manifest.js").read_text()
    assert '"suggestions":' in body and '"transferred"' in body and '"adjusted_density"' in body
    with template.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="unchanged resume"):
        main(["--config", str(cfg), "--resume"])


def test_missing_and_conflicting_template_inputs(tmp_path):
    root = tmp_path / "run"
    create_demo(root)
    cfg = configure(root / "run.yaml", mode="manual", template="mistake.json")
    with pytest.raises(ValueError, match="Only assisted"):
        load_context(cfg)
    configure(cfg, mode="automatic")
    with pytest.raises(ValueError, match="Only assisted"):
        load_context(cfg)
    configure(cfg, mode="assisted", profile="prism30_codebook_v1")
    with pytest.raises(ValueError, match="require prism30_review_v1"):
        load_context(cfg)


def test_sparse_layer_abstains():
    from prism.review.proposals import fit_layer

    gates, flags = fit_layer(np.zeros((2, 2)), [1], np.zeros((1, 2)), Settings(),
                             np.array([-.8, -.6]), np.array([.8, .8]), 0)
    assert not gates and flags[1] == "insufficient layer support"

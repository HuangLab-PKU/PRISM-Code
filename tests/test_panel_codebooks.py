"""Publication order and independent multi-panel execution contracts."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from examples.panel_demo import create_demo
from prism.codebooks import DESIGNS, FIELDS, write_codebook
from prism.gating import GateWorkspace, export_bundle
from prism.gene_calling.codebook_profile import check_production_order, load_codebook
from prism.pipeline import main
from prism.review.geometry import Settings, band_layers, pure_calibration
from prism.run_context import load_context

BOOKS = Path(__file__).resolve().parents[1] / "configs/codebooks"


@pytest.mark.parametrize("size", [30, 31, 45, 46, 63, 64])
def test_publication_tables(size, tmp_path):
    csv = BOOKS / f"prism{size}.csv"
    path = tmp_path / "book.csv"
    write_codebook(size, path)
    assert csv.read_text() == path.read_text()
    with pytest.raises(FileExistsError):
        write_codebook(size, path)
    table = pd.read_csv(path)
    assert table.gene.tolist() == [f"PRISM_{p:02d}" for p in range(1, size + 1)]
    assert tuple(table.columns) == FIELDS
    from prism.gene_calling.utils.generate_prism_codebook import ring_spiral_order_unified

    # The six inner slots on the 21-word triangle have their own publication order.
    total = 5 if size in (63, 64) else 4
    layers = 2 if size in (30, 31) else 3
    grid = table.iloc[:(size // layers) * layers]
    assert not table.duplicated(list(FIELDS[1:])).any()
    for k in range(layers):
        words = grid[grid.chn04 == k][["chn03", "chn01", "chn02"]].values.tolist()
        assert sorted(map(tuple, words)) == [
            w for w in product(range(total + 1), repeat=3) if sum(w) == total
        ]
        assert list(map(tuple, words)) == ring_spiral_order_unified(total + 1)
        assert words[0] == [total, 0, 0]
        assert words[total] == [0, total, 0]
        assert words[2 * total] == [0, 0, total]
        if total == 5:
            assert words[15:] == [[3, 1, 1], [2, 2, 1], [2, 1, 2],
                                  [1, 3, 1], [1, 2, 2], [1, 1, 3]]
    if size in (31, 46, 64):
        assert table.iloc[-1, 1:].tolist() == [0, 0, layers - 1, 0]
        paired = pd.read_csv(BOOKS / f"prism{size - 1}.csv")
        pd.testing.assert_frame_equal(grid, paired)


@pytest.mark.parametrize("grade", [1, 2, 3, 4, 7])
def test_generic_order_preserves_other_grade_counts(grade):
    from prism.codebooks import colour_triplets

    words = colour_triplets(grade)
    assert len(set(words)) == len(words) == grade * (grade + 1) // 2
    assert all(sum(word) == grade - 1 for word in words)


def test_layer_gaps_are_open_and_independent():
    band = [.1, .2, .4, .5]
    assert band_layers([0, .1, .12, .2, .3, .4, .46, .5, 1], band).tolist() == [
        0, 0, -1, 1, 1, 1, -1, 2, 2
    ]
    for invalid in ([], [.1, .2], [.1, .3, .2, .5], [.1, .2, .2, .5]):
        with pytest.raises(ValueError):
            Settings.parse({"layer_band": invalid}, 3)


def test_pure_g_requires_calibration():
    with pytest.raises(ValueError, match="calibration"):
        pure_calibration({}, DESIGNS[46])
    config = {"calibration": {"pure_layer_min": 10, "pure_layer_ratio": 2}}
    with pytest.raises(ValueError, match="unmixing"):
        pure_calibration(config, DESIGNS[64])
    config["calibration"]["unmixing"] = np.zeros((4, 4))
    with pytest.raises(ValueError, match="full-rank"):
        pure_calibration(config, DESIGNS[64])


@pytest.mark.parametrize("size", [31, 46])
def test_fixed_production_profiles_refuse_changed_design(tmp_path, size):
    directory = tmp_path / "demo"
    create_demo(directory, size)
    config = directory / "run.yaml"
    recipe = yaml.safe_load(config.read_text())
    recipe.update(schema="prism_run_v1",
                  profile="prism31_legacy_v1" if size == 31 else "prism46_v1")
    recipe.pop("calling", None)
    config.write_text(yaml.safe_dump(recipe))
    ctx = load_context(config)
    check_production_order(ctx)
    table = load_codebook(ctx)
    table.loc[[0, 1], "gene"] = table.loc[[1, 0], "gene"].values
    table.to_csv(directory / "codebook.csv", index=False)
    with pytest.raises(ValueError, match="fixed production"):
        main(["--config", str(config)])
    assert not ctx.run_dir.exists()


@pytest.mark.parametrize("size", [31, 45, 46, 63, 64])
def test_panel_review(tmp_path, size):
    directory = tmp_path / "run"
    create_demo(directory, size)
    config = directory / "run.yaml"
    if size == 46:
        # An unprinted extra slot still belongs to the 46-slot design.
        panel = pd.read_csv(directory / "panel.csv")
        panel.loc[45, ["gene", "class"]] = ["-", "unprinted"]
        panel.to_csv(directory / "panel.csv", index=False)
    if size == 45:
        # Pandas' default parser can round this band endpoint into the adjacent gap.
        cfg = yaml.safe_load(config.read_text())
        cfg["calling"]["layer_band"] = [.1, 2 / 11, .35, .4]
        raw = pd.read_csv(directory / "intensity.csv")
        raw.loc[3000, ["Ye", "B", "R", "G"]] = [0, 0, 1100, 200]
        raw.to_csv(directory / "intensity.csv", index=False)
        config.write_text(yaml.safe_dump(cfg))
    args = ["--config", str(config), "--audit"]
    assert main(args) == 0
    ctx = load_context(config)
    rd = ctx.read_dir
    validation = json.loads((rd / "validation.json").read_text())
    assert validation["status"] == "AWAITING_REVIEW"
    layers = 2 if size == 31 else 3
    assert len(validation["figures"]) == 9 + 2 * layers
    assert main(args + ["--resume"]) == 0
    calls = pd.read_csv(rd / "mapping_suggested.csv").sort_values("index")
    assert len(calls) == size * 200 and calls["index"].is_unique
    truth = calls["index"] // 200 + 1
    grid = 30 if size == 31 else 45 if size <= 46 else 63
    assert (calls.probe[truth <= grid] == truth[truth <= grid]).mean() > .98
    if grid < size:
        extra = calls[truth == size]
        assert extra.probe.eq(0 if size == 46 else size).all()
        assert extra.call_source.eq("pure_unprinted" if size == 46 else "pure_layer").all()
        assert extra.G_layer.eq(-1).all() and extra.Probability.isna().all()
    workspace = GateWorkspace(ctx)
    assert len(workspace.rows) == layers
    if size == 45:
        assert workspace.score[workspace.ids.get_loc(3000)] == 2 / 11
        assert workspace.layers[workspace.ids.get_loc(3000)] == 1
    assert len(workspace.score_info["cuts"]) == 2 * (layers - 1)
    export_bundle(ctx, directory / "bundle")
    text = (directory / "bundle/manifest.js").read_text()
    bundle = json.loads(text.strip().split(" = ", 1)[1][:-1])
    assert len(bundle["panel"]) == grid and bundle["panel_size"] == size
    doc = bundle["suggestions"]
    if layers == 3:
        assert any(g["layer"] == 2 for g in doc["gates"])
        doc["layer_cuts"] = [.05, .1, .30, .35]
        assert workspace.layer_rows(2, workspace.cuts(doc))[0].size > 0
    if grid < size:
        with (ctx.work_dir / "pure_layer.csv").open("a") as stream:
            stream.write("\n")
        with pytest.raises(ValueError, match="changed"):
            workspace.assignments(doc)


def test_optical_factors_do_not_move_the_layer_denominator():
    from prism.review.geometry import prepare_points

    raw = pd.DataFrame({"index": [7], "chn01": [2.], "chn02": [2.],
                        "chn03": [1.], "chn04": [4.]})
    settings = Settings.parse({"blue_from_g": .25, "g_ye_factor": .6, "b_g_factor": .1,
                               "layer_band": [.1, .2, .8, 1.]}, 3)
    point = prepare_points(raw, settings).iloc[0]
    assert point.layer_value == pytest.approx(np.exp(.3))
    assert point.chn02 == pytest.approx(np.exp(.1 * np.exp(.3)))
    assert point.G_layer == 2
    assert "g_ye_factor" not in Settings().geometry()


def test_invalid_pure_word_and_wrong_panel(tmp_path):
    root = tmp_path / "run"
    create_demo(root, 46)
    ctx = load_context(root / "run.yaml")
    codebook = load_codebook(ctx)
    codebook.loc[45, "chn04"] = 1
    codebook.to_csv(root / "codebook.csv", index=False)
    with pytest.raises(ValueError, match="pure-layer word"):
        load_codebook(ctx)
    pd.read_csv(root / "panel.csv").iloc[:-1].to_csv(root / "panel.csv", index=False)
    with pytest.raises(ValueError, match="each PRISM46 slot"):
        load_context(root / "run.yaml")

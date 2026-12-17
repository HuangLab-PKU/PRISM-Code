"""Test the hosted editor's exact selection and independent, read-only download."""

from io import BytesIO
import base64
import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd
from PIL import Image
import pytest
import yaml

from prism.gating import GateWorkspace
from prism.gating_server import create_server
from prism.run_context import load_context


@pytest.fixture
def context(tmp_path):
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump({"schema": "prism_run_v1", "profile": "prism30_codebook_v1",
                                     "run_id": "SAMPLE", "base_dir": ".", "panel": "panel.csv"}))
    pd.DataFrame({"probe": range(1, 31), "gene": [f"G{i}" for i in range(1, 31)],
                  "class": "RNA"}).to_csv(tmp_path / "panel.csv", index=False)
    ctx = load_context(config)
    ctx.work_dir.mkdir(parents=True)
    figures = ctx.read_dir / "figures"
    figures.mkdir(parents=True)
    pd.DataFrame({"index": range(1, 6), "CD_1": [0.1, 0.3, 0.2, 1.2, -0.1],
                  "CD_2": [0.1] * 5, "G_layer": [0] * 5, "label": [1, 1, -1, 1, 2]}
                 ).to_csv(ctx.work_dir / "intensity_labeled.csv", index=False)
    pd.DataFrame({"index": range(1, 6), "Y": range(5), "X": range(5)}
                 ).to_csv(ctx.read_dir / "position.csv", index=False)
    pd.DataFrame({"index": [1, 2, 4, 5], "Y": [0, 1, 3, 4], "X": [0, 1, 3, 4],
                  "Gene": ["G1", "G1", "G1", "G2"], "Probability": .9,
                  "probe": [1, 1, 1, 2], "G_layer": [0] * 4}
                 ).to_csv(ctx.read_dir / "mapping_gmm.csv", index=False)
    for n in (1, 2):
        Image.new("RGB", (80, 70)).save(figures / f"{n}-layer1.png")
    (figures / "layer_figures.yaml").write_text(yaml.safe_dump({
        "run_id": "SAMPLE", "width_px": 80, "height_px": 70, "XRANGE": [-1, 1],
        "YRANGE": [-1, 1], "layers": {1: {"G_layer": 0, "n_spots": 4}},
    }))
    return ctx


def gate_document(workspace, mode="gates_only"):
    return {"schema": "prism_gates_v1", "source": workspace.source, "mode": mode,
            "baseline_mapping_sha256": workspace.baseline_sha256, "view_layer": 0,
            "gates": [{"layer": 0, "probe": 1, "vertices": [[.05, 0], [.25, 0], [.25, .3], [.05, .3]]}]}


def test_preview_and_download_agree_and_do_not_include_hidden_spot(context):
    with create_server(context, 0) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/manifest.json", timeout=5) as response:
                bundle = json.load(response)
                assert response.headers["Cache-Control"] == "no-store"
                assert response.headers["Content-Security-Policy"]
            # The server and offline editor render the same lossless counts.
            from prism.gating import export_bundle
            bundle_dir = context.config_path.parent / "offline"
            export_bundle(context, bundle_dir)
            script = (bundle_dir / "manifest.js").read_text().strip()
            offline = json.loads(script.split(" = ", 1)[1][:-1])
            assert bundle["density"] == offline["density"]
            raster = bundle["density"]["layers"]["0"]
            import numpy as np
            counts = np.frombuffer(base64.b64decode(raster["counts"]), dtype="<u4")
            assert counts.sum() == 3
            document = gate_document(GateWorkspace(context))
            assert bundle["source"] == document["source"]
            request = Request(base + "/preview", data=json.dumps(document).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=5) as response:
                result = json.load(response)
            assert (result["selected"], result["visible"], result["outside"]) == (1, 3, 1)
            assert result["overlay_png"]
            request.full_url = base + "/mapping"
            with urlopen(request, timeout=5) as response:
                output = BytesIO(response.read())
            with ZipFile(output) as archive:
                manual = pd.read_csv(archive.open("mapping_manual.csv"))
                receipt = json.load(archive.open("receipt.json"))
            assert manual["index"].tolist() == [1]
            assert receipt["n_output"] == 1 and manual.Probability.isna().all()
            with pytest.raises(HTTPError, match="404"):
                urlopen(base + "/position.csv", timeout=5)
            fake_host = Request(base + "/manifest.json", headers={"Host": "other.invalid"})
            with pytest.raises(HTTPError, match="403"):
                urlopen(fake_host, timeout=5)
            request.full_url = base + "/preview"
            request.add_header("Origin", "https://other.invalid")
            with pytest.raises(HTTPError, match="403"):
                urlopen(request, timeout=5)
        finally:
            server.shutdown()
            thread.join()


def test_trim_preserves_other_calls_and_provenance(context):
    workspace = GateWorkspace(context)
    doc = gate_document(workspace, "trim")
    calls = workspace.mapping(doc, workspace.assignments(doc)).set_index("index")
    assert set(calls.index) == {1, 4, 5}
    assert calls.loc[1, "call_source"] == "manual_gate"
    assert calls.loc[5, "call_source"] == "automatic" and calls.loc[5, "Probability"] == .9
    doc["baseline_mapping_sha256"] = "changed"
    with pytest.raises(ValueError, match="automatic mapping"):
        workspace.assignments(doc)


def test_reject_self_intersection_and_wrong_id_type(context):
    workspace = GateWorkspace(context)
    doc = gate_document(workspace)
    doc["gates"][0]["vertices"] = [[0, 0], [.6, .5], [0, .4], [.5, 0]]
    with pytest.raises(ValueError, match="intersects itself"):
        workspace.assignments(doc)
    doc = gate_document(workspace)
    doc["gates"][0]["probe"] = True
    with pytest.raises(ValueError, match="non-target"):
        workspace.assignments(doc)


def test_manual_layer_cut_moves_visible_spot_in_preview_and_output(context):
    path = context.work_dir / "intensity_labeled.csv"
    spots = pd.read_csv(path)
    spots["G_layer"] = [0, 0, 0, 1, 1]
    spots["layer_value"] = [.1, .5, .2, .8, .9]
    spots.to_csv(path, index=False)
    sidecar = context.read_dir / "figures/layer_figures.yaml"
    meta = yaml.safe_load(sidecar.read_text())
    meta["G_layer_cuts"] = [.7]
    meta["layers"] = {1: {"G_layer": 0, "n_spots": 2}, 2: {"G_layer": 1, "n_spots": 2}}
    sidecar.write_text(yaml.safe_dump(meta))
    for n in (1, 2):
        Image.new("RGB", (80, 70)).save(sidecar.parent / f"{n}-layer2.png")
    workspace = GateWorkspace(context)
    assert workspace.score_info["cuts"] == [.7]
    doc = gate_document(workspace)
    doc["gates"][0].update(layer=1, vertices=[[-.3, 0], [.5, 0], [.5, .3], [-.3, .3]])
    assert workspace.assignments(doc)[1][0]["count"] == 1
    doc["layer_cuts"] = [.4]
    result = workspace.assignments(doc)
    assert result[1][0]["count"] == 2
    calls = workspace.mapping(doc, result)
    assert set(calls["index"]) == {2, 5} and set(calls.G_layer) == {1}
    assert spots.G_layer.tolist() == pd.read_csv(path).G_layer.tolist()


def test_exported_mask_matches_visible_points(context, tmp_path):
    from prism.gating import main

    bundle = tmp_path / "review"
    args = ["--config", str(context.config_path)]
    main([*args, "export", "--directory", str(bundle)])
    mask = tmp_path / "mask_1.png"
    image = Image.new("L", (80, 70))
    # Upper right quadrant, including a rejected point and excluding the left half.
    image.paste(255, (40, 0, 80, 35))
    image.save(mask)
    output = tmp_path / "calls.csv"
    command = [*args, "apply-masks", "--bundle", str(bundle), "--output", str(output)]
    gate = ["--mask", "2-layer1.png", "1", str(mask)]
    original = (context.read_dir / "mapping_gmm.csv").read_bytes()
    with pytest.raises(ValueError, match="overlap"):
        main([*command, *gate, "--mask", "1-layer1.png", "2", str(mask)])
    assert not output.exists()
    main([*command, *gate, *gate])
    result = pd.read_csv(output)
    assert set(result["index"]) == {1, 2} and len(result) == 2
    assert result.Probability.isna().all()
    assert set(result.Gene) == {"G1"}
    receipt = json.loads((tmp_path / "calls.csv.receipt.json").read_text())
    assert receipt["gate_counts"][0]["image"] == "2-layer1.png"
    assert receipt["gate_counts"][0]["mask_sha256"]
    assert [row["count"] for row in receipt["gate_counts"]] == [2, 0]
    assert (context.read_dir / "mapping_gmm.csv").read_bytes() == original
    with pytest.raises(FileExistsError):
        main([*command, *gate])


def test_refuse_wrong_mask_or_source(context, tmp_path):
    from prism.gating import apply_masks, export_bundle

    bundle = tmp_path / "review"
    export_bundle(context, bundle)
    mask = tmp_path / "mask.png"
    output = tmp_path / "manual.csv"

    def apply():
        apply_masks(context, bundle, [("1-layer1.png", "1", mask)], output)

    for size, value, error in [((70, 80), 255, "size"), ((80, 70), 120, "black"),
                               ((80, 70), 0, "No visible")]:
        Image.new("L", size, value).save(mask)
        with pytest.raises(ValueError, match=error):
            apply()
    with pytest.raises(ValueError, match="unknown"):
        apply_masks(context, bundle, [("1-layer1.png", "99", mask)], output)
    exif = Image.Exif()
    exif[274] = 3
    Image.new("L", (80, 70), 255).save(mask, exif=exif)
    with pytest.raises(ValueError, match="grayscale"):
        apply()
    manifest = bundle / "manifest.js"
    original = manifest.read_text()
    manifest.write_text(original.replace('"width": 80', '"width": 81'))
    with pytest.raises(ValueError, match="does not match"):
        apply()
    manifest.write_text(original)
    (bundle / "1-layer1.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="unchanged"):
        apply()
    with (context.read_dir / "position.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="does not match"):
        apply()
    assert not output.exists()

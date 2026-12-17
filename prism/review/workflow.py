"""Stage implementations for independent PRISM review."""

import pandas as pd
from PIL import Image
import yaml

from prism.channels import read_intensity_csv
from prism.codebooks import DESIGNS
from prism.gene_calling.codebook_profile import load_codebook
from prism.gene_calling.layer_figures import export_manual_gate_layers
from prism.qc import codebook_figures, require_qc_artifacts

from . import contract
from .geometry import Settings, prepare_points, separate_pure_layer


def prepare(ctx):
    """Freeze coordinates before fitting. Gap points stay available for revised cuts."""
    book = load_codebook(ctx)
    spec = DESIGNS[ctx.profile.slots]
    settings = Settings.parse(ctx.options, spec.layers)
    raw = read_intensity_csv(ctx.read_dir / "intensity.csv")
    grid = raw
    pure = None
    if spec.pure:
        grid, pure = separate_pure_layer(raw, ctx.acquisition, spec)
    points = prepare_points(grid, settings)
    figures = ctx.read_dir / "figures"
    codebook_figures.input_figures(raw, figures)
    codebook_figures.channel_figures(points, spec.layers, figures)
    ctx.work_dir.mkdir(parents=True, exist_ok=True)
    if pure is not None:
        pure.to_csv(ctx.work_dir / "pure_layer.csv", index=False)
    points[["index", "CD_1", "CD_2", "G_layer", "layer_value", "label"]].to_csv(
        ctx.work_dir / "intensity_labeled.csv", index=False
    )
    export_manual_gate_layers(
        points.rename(columns={"CD_1": "color_dim_1", "CD_2": "color_dim_2"}),
        points.label, [points.G_layer == k for k in range(spec.layers)], figures,
        {0: "#145576"}, label_names={0: ""}, run_id=ctx.run_id, bins=400,
        percentile=99.5,
    )
    report = {
        "mode": contract.mode(ctx), "design": contract.design(ctx),
        "input": len(raw), "intensity_excluded": len(grid) - len(points),
        "gap": int(points.G_layer.eq(-1).sum()),
        "layers": [int(points.G_layer.eq(k).sum()) for k in range(spec.layers)],
        "slot_layers": {str(i + 1): int(g) for i, g in enumerate(book.chn04)},
    }
    if pure is not None:
        report["pure_layer"] = len(pure)
        report["slot_layers"][str(spec.slots)] = -1
    contract.write_json(ctx.read_dir / "review.json", report)


def suggest(ctx):
    from prism.gating import GateWorkspace
    from .delivery import publish_counts
    from .proposals import propose
    from .plots import comparison

    workspace = GateWorkspace(ctx)
    document, diagnostics = propose(workspace)
    result = workspace.assignments(document, preview=True)
    calls = workspace.mapping(document, result, origin=contract.mode(ctx))
    directory = ctx.read_dir
    contract.write_json(directory / "suggestions.json", document)
    contract.write_json(directory / "gate_diagnostics.json", diagnostics)
    calls.to_csv(directory / contract.mapping_name(ctx), index=False)
    comparison(workspace, document, result[0], directory / "figures")
    publish_counts(ctx, calls, directory, ctx.log_dir, contract.mode(ctx))


def validate_review(ctx, audit):
    """Validate conservation, source alignment and figures without claiming human review."""
    from prism.gating import gate_source

    rd = ctx.read_dir
    mode = contract.mode(ctx)
    require_qc_artifacts(rd, "readout")
    prep = contract.read_json(rd / "review.json")
    if (prep["design"] != contract.design(ctx) or prep["mode"] != mode
            or sum(prep["layers"]) + prep["gap"] + prep["intensity_excluded"]
            + prep.get("pure_layer", 0) != prep["input"]):
        raise ValueError("Review design or spot totals differ")
    source, meta = gate_source(ctx)
    if len(meta["layers"]) != ctx.profile.layers or [
        meta["layers"][i]["n_spots"] for i in range(1, ctx.profile.layers + 1)
    ] != prep["layers"]:
        raise ValueError("Layer populations differ")
    figures = []
    for stage in contract.stages(ctx)[1:-1]:
        for name in contract.outputs(ctx, stage):
            if name.startswith("figures/") and name.endswith(".png"):
                with Image.open(rd / name) as im:
                    if im.format != "PNG" or ("-layer" in name and im.size != (800, 700)):
                        raise ValueError(f"Invalid review figure: {name}")
                    im.verify()
                figures.append(name)
    status = {"manual": "AWAITING_GATES", "assisted": "AWAITING_REVIEW",
              "automatic": "AUTOMATIC_COMPLETE"}[mode]
    result = dict(status=status, mode=mode, profile=ctx.config["profile"],
                  run_id=ctx.run_id, detected_spots=prep["input"], figures=figures,
                  biological_specificity_validated=False, human_reviewed=False,
                  validation_mode="audit" if audit else "routine")
    if mode != "manual":
        require_qc_artifacts(rd, "gene_calling")
        doc = contract.read_json(rd / "suggestions.json")
        if doc["source"] != source:
            raise ValueError("Proposal source differs")
        summary = yaml.safe_load((rd / "calling_summary.yaml").read_text())
        counts = pd.read_csv(ctx.log_dir / "gene_counts.csv")
        if (counts.probe.tolist() != sorted(ctx.panel)
                or summary["mode"] != mode
                or summary["n_detected"] != prep["input"]
                or summary["n_calls_total"] + summary["n_other"] != prep["input"]
                or counts.n_spots.sum() != summary["n_calls_total"]):
            raise ValueError("Review count conservation failed")
        if audit:
            from prism.gating import GateWorkspace

            ws = GateWorkspace(ctx)
            replay = ws.mapping(doc, ws.assignments(doc, preview=True), origin=mode)
            saved = pd.read_csv(rd / contract.mapping_name(ctx), keep_default_na=False,
                                dtype={"Gene": str})
            pd.testing.assert_frame_equal(saved.drop(columns="Probability"),
                                          replay.drop(columns="Probability"), check_dtype=False)
            actual = saved.probe.value_counts().reindex(counts.probe, fill_value=0)
            if not (actual.to_numpy() == counts.n_spots.to_numpy()).all():
                raise ValueError("Per-slot counts disagree with the reviewed mapping")
            if not saved.Probability.eq("").all():
                raise ValueError("Polygon assignments cannot carry a model posterior")
        result.update(called_spots=summary["n_calls_total"], other=summary["n_other"])
    contract.write_json(rd / "validation.json", result)
    print(f"{status}: {rd}", flush=True)

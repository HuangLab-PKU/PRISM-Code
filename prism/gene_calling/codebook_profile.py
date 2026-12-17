"""Explicit codebook-GMM recipes on the shared run contract."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from prism.channels import PRISM_CHANNELS, read_intensity_csv, require_prism_channels
from prism.codebooks import DESIGNS, FIELDS
from prism.gene_calling.layer_figures import export_manual_gate_layers
from prism.gene_calling.methods.codebook_gmm_method import CodebookGMMMethod
from prism.qc import codebook_figures, generate_gene_calling_qc


def load_codebook(ctx):
    codebook = pd.read_csv(ctx.resolve(ctx.config["codebook"]))
    expected = [f"PRISM_{slot:02d}" for slot in sorted(ctx.panel)]
    if "gene" not in codebook or codebook.gene.duplicated().any() or set(codebook.gene) != set(expected):
        raise ValueError(f"Codebook must explicitly identify all {ctx.profile.slots} slots")
    require_prism_channels(codebook.columns)
    codebook = codebook.set_index("gene").loc[expected].reset_index()
    layer = ctx.profile.layer_axis
    axes = list(ctx.profile.color_axes)
    words = codebook[list(PRISM_CHANNELS)]
    if not all(pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v)
               for v in words.dtypes):
        raise ValueError("Codebook grade columns must be numeric")
    pure_slots = codebook[axes].sum(axis=1) == 0
    spec = DESIGNS[ctx.profile.slots]
    upper_grade = spec.colour_sum
    color_words = words.loc[~pure_slots]
    if (words.duplicated().any() or not color_words[axes].sum(axis=1).eq(upper_grade).all()
            or not color_words[layer].isin(range(ctx.profile.layers)).all()
            or not words.apply(lambda col: col.between(0, upper_grade)
                               & (col % 1 == 0)).all().all()):
        raise ValueError("Codebook must contain distinct, valid integer grade words")
    if not spec.pure and pure_slots.any():
        raise ValueError(f"PRISM{spec.slots} has no pure-layer codeword")
    if spec.pure and (len(color_words) != spec.grid_size
                      or words.loc[pure_slots, layer].tolist() != [spec.layers - 1]):
        raise ValueError(f"PRISM{spec.slots} requires exactly one valid pure-layer word")
    if ctx.review and spec.pure and not pure_slots.iloc[-1]:
        raise ValueError("Review expects the pure-layer slot last")
    return codebook


def check_production_order(ctx):
    """The historical PR31 and PR46 fitters have a fixed physical label order."""
    book = load_codebook(ctx)
    expected = DESIGNS[ctx.profile.slots].words()
    if not np.array_equal(book[list(FIELDS[1:])].to_numpy(), expected):
        raise ValueError("Codebook differs from the fixed production slot order")


def gmm(ctx):
    codebook = load_codebook(ctx)
    layer = ctx.profile.layer_axis
    axes = list(ctx.profile.color_axes)
    pure_slots = codebook[axes].sum(axis=1) == 0
    roles = {channel: "layer" if channel == layer else "color" for channel in PRISM_CHANNELS}
    intensity = read_intensity_csv(ctx.read_dir / "intensity.csv")
    require_prism_channels(intensity.columns)
    figures = ctx.read_dir / "figures"
    codebook_figures.input_figures(intensity, figures)
    pure = intensity.iloc[:0].copy()
    if ctx.profile.implementation == "prism64":
        calibration = ctx.acquisition.get("calibration", {})
        matrix = np.asarray(calibration.get("unmixing"), dtype=float)
        minimum = float(calibration.get("pure_layer_min", np.nan))
        ratio = float(calibration.get("pure_layer_ratio", np.nan))
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                or not np.isfinite([minimum, ratio]).all() or min(minimum, ratio) <= 0):
            raise ValueError("PRISM64 requires measured unmixing and pure-layer thresholds")
        values = intensity[list(PRISM_CHANNELS)].to_numpy(float)
        intensity[list(PRISM_CHANNELS)] = (values @ matrix.T).clip(min=0)
        sums = intensity[axes].sum(axis=1)
        special = (intensity[layer] >= minimum) & (intensity[layer] > ratio * sums)
        pure = intensity.loc[special].assign(
            G_layer=-1, label=int(codebook.index[pure_slots][0]) + 1, confidence=np.nan,
        )
        intensity = intensity.loc[~special]
    # A zero colour denominator has no location in the PRISM triangle.
    signal = intensity.loc[intensity[axes].sum(axis=1) > 0].copy()
    code_slots = codebook.index[~pure_slots].to_numpy() + 1
    codebook = codebook.loc[~pure_slots].reset_index(drop=True)
    classifier = CodebookGMMMethod({}, codebook, roles)
    classifier.fit(signal)
    result = classifier.predict(signal)
    grades = codebook[layer].to_numpy()
    unique_grades = np.unique(grades)
    if len(unique_grades) != ctx.profile.layers:
        raise ValueError(f"Codebook must declare {ctx.profile.layers} layer grades")
    proportions = signal[axes].div(signal[axes].sum(axis=1), axis=0).to_numpy()
    coord = pd.DataFrame({
        "color_dim_1": (proportions[:, 1] - proportions[:, 0]) / np.sqrt(2),
        "color_dim_2": proportions[:, 2] / np.sqrt(2)
        - (proportions[:, 0] + proportions[:, 1]) / 2,
    })
    labels = code_slots[result.labels]
    layers = np.searchsorted(unique_grades, grades[result.labels])
    confidence = result.probabilities.max(axis=1)
    colors = plt.get_cmap("tab20")
    export_manual_gate_layers(
        coord, labels, [layers == n for n in range(ctx.profile.layers)],
        ctx.read_dir / "figures", {n: colors((n - 1) % 20) for n in ctx.panel},
        label_names={slot: f"PR{slot} {gene}" for slot, gene in ctx.panel.items()},
        run_id=ctx.run_id,
    )
    ctx.work_dir.mkdir(parents=True, exist_ok=True)
    labels_table = signal.assign(
        CD_1=coord.color_dim_1.to_numpy(), CD_2=coord.color_dim_2.to_numpy(),
        G_layer=layers, label=labels, confidence=confidence,
        layer_value=signal[layer] / signal[axes].sum(axis=1),
    )
    if len(pure):
        labels_table = pd.concat([labels_table, pure], ignore_index=True)
    codebook_figures.fit_figures(labels_table, ctx.profile.layers, figures)
    labels_table.to_csv(ctx.work_dir / "intensity_labeled.csv", index=False)


def annotate(ctx):
    spots = pd.read_csv(ctx.work_dir / "intensity_labeled.csv")
    positions = pd.read_csv(ctx.read_dir / "position.csv")
    if not spots["index"].is_unique or not spots["index"].isin(positions["index"]).all():
        raise ValueError("Codebook GMM calls must have unique, known spot IDs")
    mapping = spots.merge(positions, on="index", validate="one_to_one")
    mapping["Gene"] = mapping.label.map(ctx.panel)
    mapping["class"] = mapping.label.map(ctx.classes)
    mapping["probe"] = mapping.label
    mapping = mapping.rename(columns={"confidence": "Probability"})
    per_probe = {
        slot: {"probe": slot, "gene": ctx.panel[slot], "class": ctx.classes[slot],
               "n_spots": int(count)}
        for slot, count in mapping.probe.value_counts().reindex(ctx.panel, fill_value=0).items()
    }
    summary = {
        "n_probes": len(ctx.panel), "n_printed": sum(c != "unprinted" for c in ctx.classes.values()),
        "n_detected": len(positions), "n_calls_total": len(mapping), "per_probe": per_probe,
    }
    mapping[["index", "Y", "X", "Gene", "Probability", "probe", "class", "G_layer"]].to_csv(
        ctx.read_dir / "mapping_gmm.csv", index=False,
    )
    pd.DataFrame(per_probe.values()).to_csv(ctx.log_dir / "gene_counts.csv", index=False)
    (ctx.read_dir / "calling_summary.yaml").write_text(
        yaml.safe_dump(summary), encoding="utf-8",
    )
    codebook_figures.panel_figures(mapping, ctx.panel, ctx.read_dir / "figures")
    generate_gene_calling_qc(
        mapping, ctx.read_dir, ctx.run_id, detected_spots=len(positions),
        features=list(ctx.panel.values()),
        excluded_features=[ctx.panel[n] for n in ctx.panel if ctx.classes[n] == "unprinted"],
    )

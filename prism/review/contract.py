"""PRISM review stage contracts and provenance."""

import hashlib
import json

from prism.codebooks import DESIGNS
from .geometry import Settings

PROFILE = "prism30_review_v1"
MODES = ("manual", "assisted", "automatic")
PREPARE = (
    "intensity_labeled.csv", "review.json", "figures/layer_figures.yaml",
    "figures/hist_raw.png", "figures/hist_intensity.png", "figures/ColorSpace_3view.png",
    "figures/hist_chn.png", "figures/hist_chn_layer.png",
)
SUGGEST = (
    "suggestions.json", "gate_diagnostics.json", "gene_counts.csv",
    "gene_calling_qc.png", "gene_calling_qc.json", "calling_summary.yaml",
    "figures/ColorSpace_gates.png", "figures/ColorSpace_rejected.png",
    "figures/gene_distribution.png", "figures/spatial_genes.png",
)


def mode(ctx):
    return ctx.config.get("mode", "assisted")


def stages(ctx):
    if mode(ctx) == "manual":
        return ("readout", "prepare", "validate")
    return ("readout", "prepare", "suggest", "validate")


def mapping_name(ctx):
    return "mapping_automatic.csv" if mode(ctx) == "automatic" else "mapping_suggested.csv"


def outputs(ctx, stage):
    if stage == "prepare":
        extra = ("pure_layer.csv",) if DESIGNS[ctx.profile.slots].pure else ()
        layers = range(1, ctx.profile.layers + 1)
        return (*PREPARE, *extra,
                *(f"figures/{view}-layer{k}.png" for view in (1, 2) for k in layers))
    if stage == "suggest":
        return (*SUGGEST, mapping_name(ctx))
    raise ValueError(f"Unknown review stage: {stage}")


def check_config(config, layers):
    if config.get("mode", "assisted") not in MODES:
        raise ValueError("Choose mode manual, assisted or automatic")
    if config.get("publish_density"):
        raise ValueError("Gate assignments have no Q20 posterior. Publish reviewed counts separately.")
    if "template" in config:
        if config.get("mode", "assisted") != "assisted":
            raise ValueError("Only assisted review accepts a template")
        if not isinstance(config["template"], str) or not config["template"].strip():
            raise ValueError("Expected a template path")
    options = config.get("calling")
    Settings.parse({} if options is None else options, layers)


def design(ctx):
    path = ctx.resolve(ctx.config["codebook"])
    return {
        "codebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "panel_sha256": ctx.panel_sha256,
        "acquisition_sha256": ctx.acquisition_sha256,
        "geometry": Settings.parse(ctx.options, ctx.profile.layers).geometry(),
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

"""Emit one row per input. Every abstention has an explicit reason."""

import numpy as np
import pandas as pd


def complete_mapping(workspace, document, evidence, origin):
    ctx = workspace.ctx
    positions = pd.read_csv(ctx.read_dir / "position.csv", usecols=["index", "Y", "X"])
    if (not positions["index"].is_unique or len(positions) != workspace.review["input"]
            or not np.isfinite(positions[["X", "Y"]].to_numpy()).all()):
        raise ValueError("Position table differs from the prepared population")
    indices = pd.Index(positions["index"]).get_indexer(workspace.ids)
    if (indices < 0).any():
        raise ValueError("Unknown spot IDs in the review")
    layers = workspace.layer_numbers(slice(None), workspace.cuts(document))
    probe = np.zeros(len(positions), dtype=np.int32)
    probe[indices] = evidence
    layer = np.full(len(positions), -1, dtype=np.int8)
    layer[indices] = layers
    reason = np.full(len(positions), "intensity", dtype=object)
    reason[indices] = np.where(layers == -1, "layer_gap", "outside_gates")
    reason[probe > 0] = origin
    if "pure_layer" in workspace.review:
        pure = pd.read_csv(ctx.work_dir / "pure_layer.csv")["index"]
        selected = pd.Index(positions["index"]).get_indexer(pure)
        if (len(pure) != workspace.review["pure_layer"] or not pure.is_unique
                or (selected < 0).any() or np.any(reason[selected] != "intensity")):
            raise ValueError("Pure-layer and grid spots must be disjoint and identifiable")
        slot = ctx.profile.slots
        if ctx.classes[slot] == "unprinted":
            reason[selected] = "pure_unprinted"
        else:
            probe[selected] = slot
            reason[selected] = "pure_layer"
    positions["Gene"] = pd.Series(probe).map({0: "Other", **ctx.panel})
    positions["Probability"] = np.nan
    positions["probe"] = probe
    positions["G_layer"] = layer
    positions["call_source"] = reason
    return positions

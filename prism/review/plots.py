"""Diagnostics for the actual selector, independent of posterior thresholds."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from prism.qc.codebook_figures import _density, _save


def comparison(workspace, document, evidence, directory, *, reviewed=False):
    cuts = workspace.cuts(document)
    limits = list(zip(workspace.lower, workspace.upper))
    for rejected in (False, True):
        n = len(workspace.rows)
        fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5), layout="constrained")
        for layer, ax in enumerate(axes):
            rows, _ = workspace.layer_rows(layer, cuts)
            if rejected:
                rows = rows[evidence[rows] == 0]
            _density(ax, *workspace.points[rows].T, limits)
            for gate in document["gates"]:
                if gate["layer"] == layer:
                    vertices = np.asarray(gate["vertices"])
                    ax.add_patch(Polygon(vertices, fill=False, lw=.8, ec="cyan"))
                    ax.text(*vertices.mean(axis=0), str(gate["probe"]), ha="center",
                            color="white", fontsize=7, va="center",
                            bbox=dict(facecolor="#17374a", edgecolor="none", alpha=.75, pad=.4))
            ax.set(xlabel="CD1", ylabel="CD2", title=f"G = {layer}   /   {len(rows):,} spots")
        title = "reviewed" if reviewed else "proposed"
        fig.suptitle(f"Outside {title} gates" if rejected else f"{title.title()} gates on the full layers")
        _save(fig, directory, "ColorSpace_rejected" if rejected else "ColorSpace_gates")

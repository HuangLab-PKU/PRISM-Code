"""Full-population diagnostics for the codebook profiles."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from prism.channels import PRISM_CHANNELS
from prism.gene_calling.layer_figures import XRANGE, YRANGE


def _save(fig, directory: Path, stem: str) -> None:
    try:
        fig.savefig(directory / f"{stem}.png", dpi=155, bbox_inches="tight")
    finally:
        plt.close(fig)


def _density(ax, x, y, limits) -> None:
    counts, _, _ = np.histogram2d(x, y, bins=(320, 280), range=limits)
    ax.set_facecolor("#09051b")
    ax.imshow(
        counts.T, extent=[*limits[0], *limits[1]], origin="lower",
        aspect="auto", cmap="inferno", norm=LogNorm(1, max(2, counts.max())),
    )


def input_figures(raw: pd.DataFrame, directory: Path) -> None:
    """Show all detections before unmixing, layer assignment or confidence cuts."""
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3), layout="constrained")
    for ax, channel in zip(axes, PRISM_CHANNELS):
        ax.hist(np.log1p(raw[channel]), bins=100, color="#336987")
        ax.set(title=channel, xlabel="ln(1 + intensity)")
    axes[0].set_ylabel("Detections")
    fig.suptitle(f"Raw channels   /   {len(raw):,} detections")
    _save(fig, directory, "hist_raw")

    total = raw[list(PRISM_CHANNELS[:3])].sum(axis=1)
    positive = total > 0
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.hist(np.log1p(total), bins=120, color="#336987")
    ax.set(xlabel="ln(1 + A)", ylabel="Detections",
           title=f"Raw colour sum A   /   {int((~positive).sum()):,} zero denominators")
    _save(fig, directory, "hist_intensity")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    if positive.any():
        # Bin unfiltered raw ratios. Zero denominators have no projection.
        a = total[positive]
        ye, blue, red, g = (raw.loc[positive, ch] / a for ch in PRISM_CHANNELS)
        x = (blue - ye) / np.sqrt(2)
        y = red / np.sqrt(2) - (ye + blue) / 2
        score = np.log1p(g)
        vertical = [0, max(float(score.max()), 0.01)]
        _density(axes[0], x, y, [XRANGE, YRANGE])
        _density(axes[1], x, score, [XRANGE, vertical])
        _density(axes[2], y, score, [YRANGE, vertical])
    for ax, xlab, ylab in zip(axes, ("CD1", "CD1", "CD2"),
                              ("CD2", "ln(1 + G/A)", "ln(1 + G/A)")):
        ax.set(xlabel=xlab, ylabel=ylab)
    fig.suptitle(f"Raw colour space   /   {positive.sum():,} positive sums   /   log counts per view")
    _save(fig, directory, "ColorSpace_3view")


def fit_figures(spots: pd.DataFrame, layers: int, directory: Path) -> None:
    channel_figures(spots, layers, directory)
    grid = spots.loc[spots.G_layer >= 0]
    classification_figures(grid, layers, directory)


def channel_figures(spots, layers, directory):
    """Keep the continuous score visible alongside the inferred layers."""
    grid = spots.loc[spots.G_layer >= 0]
    total = grid[list(PRISM_CHANNELS[:3])].sum(axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), layout="constrained")
    for ax, ch in zip(axes, PRISM_CHANNELS):
        ax.hist(grid[ch] / total, bins=100, range=(0, 1), color="#336987")
        ax.set_xlabel(f"{ch} / A")
    axes[0].set_ylabel("Grid spots")
    fig.suptitle("Colour fractions on the displayed layers")
    _save(fig, directory, "hist_chn")

    score = np.log1p(grid.layer_value)
    bins = np.histogram_bin_edges(np.log1p(spots.layer_value.dropna()), bins=120)
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for k in range(layers):
        ax.hist(score[grid.G_layer == k], bins=bins, alpha=.65, label=f"G = {k}")
    gap = spots.loc[spots.G_layer < 0, "layer_value"].dropna()
    if len(gap):
        ax.hist(np.log1p(gap), bins=bins, alpha=.6, label="Gap")
    ax.set(xlabel="ln(1 + G/A)", ylabel="Grid spots", title="Layer score by assigned grade")
    ax.legend()
    _save(fig, directory, "hist_chn_layer")


def classification_figures(grid, layers, directory):
    for cutoff, suffix in ((0, ""), (.8, "_confident")):
        fig, axes = plt.subplots(1, layers, figsize=(5 * layers, 4.5), layout="constrained")
        for k, ax in enumerate(axes):
            sub = grid[(grid.G_layer == k) & (grid.confidence >= cutoff)]
            for slot, group in sub.groupby("label"):
                ax.scatter(group.CD_1, group.CD_2, s=1, lw=0, alpha=.45,
                           color=plt.get_cmap("tab20")((int(slot) - 1) % 20))
                ax.text(group.CD_1.median(), group.CD_2.median(), str(int(slot)),
                        ha="center", va="center", fontsize=8,
                        bbox=dict(facecolor="white", alpha=.75, edgecolor="none", pad=.6))
            ax.set(xlim=XRANGE, ylim=YRANGE, xlabel="CD1", ylabel="CD2",
                   title=f"G = {k}    /    {len(sub):,} spots")
        fig.suptitle("All grid calls" if not cutoff else "Grid calls with posterior ≥ 0.80")
        _save(fig, directory, "ColorSpace_GMM" + suffix)


def panel_figures(mapping: pd.DataFrame, panel: dict, directory: Path) -> None:
    """Keep zero-count slots in the abundance and spatial views."""
    slots = sorted(panel)
    groups = mapping.groupby("probe")
    counts = groups.size().reindex(slots, fill_value=0)
    fig, ax = plt.subplots(figsize=(max(10, len(slots) * .3), 4), layout="constrained")
    ax.bar(slots, counts, color="#336987")
    ax.set_xticks(slots, [f"{p}  {panel[p]}" for p in slots], rotation=90, fontsize=7)
    ax.set(ylabel="Calls", title="Calls by panel slot")
    _save(fig, directory, "gene_distribution")

    columns = 6 if len(slots) == 30 else 8
    rows = (len(slots) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.5, rows * 2.5),
                             layout="constrained")
    limits = [(mapping[c].min() - .5, mapping[c].max() + .5) for c in ("X", "Y")]
    for ax in axes.flat[len(slots):]:
        ax.set_axis_off()
    for ax, p in zip(axes.flat, slots):
        if counts[p]:
            sub = groups.get_group(p)
            hist, _, _ = np.histogram2d(sub.X, sub.Y, bins=100, range=limits)
            ax.imshow(hist.T, cmap="magma", origin="upper", interpolation="nearest")
        ax.set_title(f"{p}  {panel[p]}   ·   {counts[p]:,}", fontsize=8)
        ax.set_axis_off()
    fig.suptitle("Spatial counts   /   same field, independent brightness per slot")
    _save(fig, directory, "spatial_genes")

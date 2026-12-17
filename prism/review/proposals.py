"""Fit each layer separately. Proposals are ordinary editable polygons."""

import numpy as np
from scipy.ndimage import gaussian_filter, label
from skimage.measure import approximate_polygon, find_contours

from prism.channels import PRISM_CHANNELS
from prism.codebooks import DESIGNS
from prism.gating import polygon_vertices
from prism.gene_calling.anchored import AnchoredMixture
from prism.gene_calling.codebook_profile import load_codebook

from .contract import read_json
from .geometry import Settings, project
from .templates import transfer

# In gate coordinates each grid cell covers 2 x 2 display pixels.
BINS = (400, 350)


def _outline(mask, lower, step, peak):
    """Keep one supported island. Do not wrap disconnected or hollow regions."""
    regions, count = label(mask)
    island = regions == regions[peak]
    rings = find_contours(np.pad(island, 1), .5)
    if len(rings) != 1:
        return None, "ambiguous contour"
    for tolerance in (.6, 1., 1.5):
        outline = approximate_polygon(rings[0], tolerance)[:-1]
        if 3 <= len(outline) <= 256:
            return lower + (outline - .5) * step, "split peak" if count > 1 else "ok"
    return None, "irregular contour"


def fit_layer(points, slots, anchors, settings, lower, upper, layer):
    """Bound EM cost independently of the full-population density estimate."""
    if len(points) < settings.min_spots:
        return [], {p: "insufficient layer support" for p in slots}
    sample = points
    if len(points) > 50000:
        sample = points[np.random.default_rng(layer).choice(len(points), 50000, replace=False)]
    model = AnchoredMixture(anchors, .42).fit(sample)
    hist = np.histogram2d(*points.T, bins=BINS, range=np.column_stack((lower, upper)))[0]
    smooth = gaussian_filter(hist, 1.6)
    step = (upper - lower) / BINS
    grid = np.indices(BINS).reshape(2, -1).T
    xy = lower + (grid + .5) * step
    winner, posterior, _ = model.classify(xy)
    distance = np.linalg.norm(xy - model.means[winner], axis=1)
    # An isolated outlier may have posterior 1. Both absolute support and
    # proximity are required, including for an otherwise empty colour slot.
    radius = np.minimum(3.2 * model.sigma, .52 * model.spacing)
    allowed = (posterior >= settings.posterior) & (distance < radius[winner])
    owner = np.where(allowed, winner, -1).reshape(BINS)
    polygons, flags = [], {}
    for k, probe in enumerate(slots):
        region = owner == k
        flags[probe] = "missing or diffuse"
        if hist[region].sum() < settings.min_spots:
            continue
        peak = np.unravel_index(np.argmax(np.where(region, smooth, 0)), BINS)
        height = smooth[peak]
        # Exclude sparse tails. The contrast test rejects uniform background.
        floor = max(settings.density_fraction * height, .04)
        if height <= max(floor, 2 * np.median(smooth[region])):
            continue
        boundary, flag = _outline(region & (smooth >= floor), lower, step, peak)
        if boundary is None:
            flags[probe] = flag
            continue
        peak_xy = lower + (np.array(peak) + .5) * step
        shift = np.linalg.norm(peak_xy - anchors[k]) / model.spacing[k]
        if shift > .55:
            flags[probe] = "peak outside anchor"
            continue
        if shift > .35:
            flag = "shifted peak"
        flags[probe] = flag
        polygons.append({"layer": layer, "probe": probe, "vertices": boundary.tolist()})
    return polygons, flags


def propose(workspace):
    ctx = workspace.ctx
    spec = DESIGNS[ctx.profile.slots]
    cfg = Settings.parse(ctx.options, spec.layers)
    template = ctx.config.get("template")
    cuts = None
    if template:
        gates, flags, cuts = transfer(workspace, read_json(ctx.resolve(template)), cfg)
    else:
        gates, flags = [], {}
        book = load_codebook(ctx)
        grid = book.iloc[:spec.grid_size]
        for k, indices in workspace.rows.items():
            rows = grid[grid.chn04 == k]
            anchors = project(rows[list(PRISM_CHANNELS[:3])].to_numpy(float) / spec.colour_sum)
            slots = [int(j) + 1 for j in rows.index]
            proposals, problems = fit_layer(
                workspace.points[indices], slots, anchors, cfg,
                workspace.lower, workspace.upper, k,
            )
            gates.extend(proposals)
            flags.update(problems)
    # Validate with the very same continuous selector used by hosted/CLI review.
    accepted = []
    for gate in gates:
        slot = gate["probe"]
        if ctx.classes[slot] == "unprinted":
            flags[slot] = "unprinted control"
            continue
        try:
            vertices = polygon_vertices(gate["vertices"], workspace.lower, workspace.upper)
        except ValueError:
            flags[slot] = "invalid contour"
            continue
        hits = workspace.select(gate["layer"], vertices, cuts)
        if len(hits) < cfg.min_spots:
            flags[slot] = "too few spots"
            continue
        accepted.append(gate)
    doc = {"schema": "prism_gates_v1", "source": workspace.source, "mode": "gates_only",
           "layer_cuts": list(cuts) if cuts else None, "gates": accepted}
    _, _, conflicts = workspace.assignments(doc, preview=True)
    disputed = {p for item in conflicts for p in item["probes"]}
    for slot in disputed:
        flags[slot] = "overlap: redraw"
    doc["gates"] = [gate for gate in accepted if gate["probe"] not in disputed]
    if spec.pure:
        flags[spec.slots] = "pure layer"
    for slot, kind in ctx.classes.items():
        if kind == "unprinted":
            flags[slot] = "unprinted control"
    diagnostics = {"method": "template" if template else "layer_gmm_density",
                   "flags": {str(k): flags.get(k, "not in template") for k in ctx.panel},
                   "conflicts": conflicts}
    return doc, diagnostics

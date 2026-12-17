"""Independent colour geometry for PRISM. No classifier is used here."""

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np
import pandas as pd

from prism.channels import PRISM_CHANNELS, require_prism_channels
from prism.codebooks import Design


@dataclass(frozen=True)
class Settings:
    # Canonical order: Ye, B, R, G. Input files always contain raw intensities.
    gains: tuple = (1., 1., 1., 1.)
    blue_from_g: float = 0.
    g_ye_factor: float = 0.
    b_g_factor: float = 0.
    min_total: float = 0.
    max_colour: float | None = None
    layer_band: tuple = (.10, .15)
    min_spots: int = 20
    posterior: float = .8
    density_fraction: float = .025

    @classmethod
    def parse(cls, options, layers=2):
        if not isinstance(options, dict) or set(options) - set(cls.__dataclass_fields__):
            raise ValueError("Unknown PRISM review setting")
        if "max_colour" in options and options["max_colour"] is None:
            raise ValueError("Omit max_colour for no upper bound")
        obj = cls(**options)
        for values, length in ((obj.gains, 4), (obj.layer_band, 2 * (layers - 1))):
            if not isinstance(values, (list, tuple)) or len(values) != length:
                raise ValueError(f"Expected four gains and {2 * (layers - 1)} layer boundaries")
        numbers = [*obj.gains, *obj.layer_band, obj.blue_from_g, obj.min_total,
                   obj.posterior, obj.density_fraction, obj.g_ye_factor, obj.b_g_factor]
        if obj.max_colour is not None:
            numbers.append(obj.max_colour)
        if not all(type(x) in (float, int) and isfinite(x) for x in numbers):
            raise ValueError("Review parameters must be finite numbers")
        if (min(obj.gains) <= 0
                or min(obj.blue_from_g, obj.g_ye_factor, obj.b_g_factor, obj.min_total) < 0
                or (obj.max_colour is not None and obj.max_colour <= 0)
                or obj.layer_band[0] < 0 or not np.all(np.diff(obj.layer_band) > 0)
                or not .5 < obj.posterior <= 1 or not 0 < obj.density_fraction < 1
                or type(obj.min_spots) is not int or obj.min_spots < 3):
            raise ValueError("Invalid PRISM calibration, layer band or gate support")
        return obj

    def geometry(self):
        return {k: list(v) if isinstance(v, tuple) else v
                for k, v in asdict(self).items()
                if k in ("gains", "blue_from_g", "min_total", "max_colour", "layer_band")
                or (k in ("g_ye_factor", "b_g_factor") and v != 0)}


def band_layers(score, band):
    """Both endpoints belong to the respective layer. Only the open gap abstains."""
    score = np.asarray(score)
    layers = np.zeros(score.shape, dtype=np.int8)
    for k, (low, high) in enumerate(zip(band[::2], band[1::2]), 1):
        layers[(score > low) & (score < high)] = -1
        layers[score >= high] = k
    return layers


def pure_calibration(acquisition: dict, spec: Design):
    """Validate a measured pure-layer rule independently of the grid cutoffs."""
    cal = acquisition.get("calibration")
    if not isinstance(cal, dict):
        raise ValueError(f"PRISM{spec.slots} needs pure-layer calibration")
    minimum, ratio = cal.get("pure_layer_min"), cal.get("pure_layer_ratio")
    if not all(type(v) in (float, int) and isfinite(v) and v > 0 for v in (minimum, ratio)):
        raise ValueError("Expected positive pure_layer_min and pure_layer_ratio")
    if spec.slots == 64 and "unmixing" not in cal:
        raise ValueError("PRISM64 requires a measured unmixing matrix")
    matrix = np.asarray(cal.get("unmixing", np.eye(4)), dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix) < 4):
        raise ValueError("Expected a finite, full-rank 4 by 4 unmixing matrix")
    return matrix, minimum, ratio


def separate_pure_layer(raw: pd.DataFrame, acquisition: dict, spec: Design):
    """Partition once, before colour-only exclusions. Keep input intensities intact."""
    matrix, minimum, ratio = pure_calibration(acquisition, spec)
    values = raw[list(PRISM_CHANNELS)].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Raw intensities must be finite and nonnegative")
    corrected = (values @ matrix.T).clip(min=0)
    if not np.isfinite(corrected).all():
        raise ValueError("Non-finite unmixed intensities")
    g = corrected[:, 3]
    selected = (g >= minimum) & (g > ratio * corrected[:, :3].sum(axis=1))
    grid = raw.loc[~selected, ["index"]].copy()
    grid[list(PRISM_CHANNELS)] = corrected[~selected]
    return grid, raw.loc[selected, ["index"]]


def project(values):
    """Project canonical three-channel colour fractions into the gate plane."""
    yellow, blue, red = values.T
    return np.column_stack(((blue - yellow) / np.sqrt(2),
                            red / np.sqrt(2) - (yellow + blue) / 2))


def prepare_points(raw: pd.DataFrame, settings: Settings):
    require_prism_channels(raw.columns)
    if (not raw["index"].is_unique or raw["index"].isna().any()
            or not pd.api.types.is_integer_dtype(raw["index"])):
        raise ValueError("Raw spot IDs must be unique")
    values = raw[list(PRISM_CHANNELS)].to_numpy(dtype=float, copy=True)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Raw intensities must be finite and nonnegative")
    values[:, 1] = np.maximum(values[:, 1] - settings.blue_from_g * values[:, 3], 0)
    values *= settings.gains
    if not np.isfinite(values).all():
        raise ValueError("Non-finite corrected intensities")
    colour = values[:, :3].sum(axis=1)
    valid = (colour > 0) & (colour + values[:, 3] >= settings.min_total)
    if settings.max_colour is not None:
        valid &= colour <= settings.max_colour
    if not valid.any():
        raise ValueError("No spots with positive colour sum passed intensity QC")
    kept = values[valid]
    denominator = colour[valid]
    # Optional optical corrections are applied after intensity QC. The G score
    # uses the original colour denominator, before correcting the blue fraction.
    score = kept[:, 3] / denominator
    with np.errstate(over="raise", invalid="raise"):
        if settings.g_ye_factor:
            score *= np.exp(settings.g_ye_factor * kept[:, 0] / denominator)
        if settings.b_g_factor:
            kept[:, 1] *= np.exp(settings.b_g_factor * score)
            denominator = kept[:, :3].sum(axis=1)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite corrected colour ratio")
    # Preserve the operation order of the publication projection at gate edges.
    x = (kept[:, 1] - kept[:, 0]) / np.sqrt(2) / denominator
    y = (kept[:, 2] / np.sqrt(2) - (kept[:, 1] + kept[:, 0]) / 2) / denominator
    points = pd.DataFrame(kept, columns=PRISM_CHANNELS)
    points.insert(0, "index", raw["index"].to_numpy()[valid])
    points["CD_1"], points["CD_2"] = x, y
    points["layer_value"] = score
    points["G_layer"] = band_layers(score, settings.layer_band)
    # Zero is a neutral display category. A gap point may re-enter after editing.
    points["label"] = 0
    return points

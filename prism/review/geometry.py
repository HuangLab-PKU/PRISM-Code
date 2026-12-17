"""Independent colour geometry for PRISM30. No classifier is used here."""

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np
import pandas as pd

from prism.channels import PRISM_CHANNELS, require_prism_channels


@dataclass(frozen=True)
class Settings:
    # Canonical order: Ye, B, R, G. Input files always contain raw intensities.
    gains: tuple = (1., 1., 1., 1.)
    blue_from_g: float = 0.
    min_total: float = 0.
    max_colour: float | None = None
    layer_band: tuple = (.10, .15)
    min_spots: int = 20
    posterior: float = .8
    density_fraction: float = .025

    @classmethod
    def parse(cls, options):
        if not isinstance(options, dict) or set(options) - set(cls.__dataclass_fields__):
            raise ValueError("Unknown PRISM30 review setting")
        if "max_colour" in options and options["max_colour"] is None:
            raise ValueError("Omit max_colour for no upper bound")
        obj = cls(**options)
        for values, length in ((obj.gains, 4), (obj.layer_band, 2)):
            if not isinstance(values, (list, tuple)) or len(values) != length:
                raise ValueError("Expected four gains and two layer boundaries")
        numbers = [*obj.gains, *obj.layer_band, obj.blue_from_g, obj.min_total,
                   obj.posterior, obj.density_fraction]
        if obj.max_colour is not None:
            numbers.append(obj.max_colour)
        if not all(type(x) in (float, int) and isfinite(x) for x in numbers):
            raise ValueError("Review parameters must be finite numbers")
        if (min(obj.gains) <= 0 or obj.blue_from_g < 0 or obj.min_total < 0
                or (obj.max_colour is not None and obj.max_colour <= 0)
                or not 0 <= obj.layer_band[0] < obj.layer_band[1]
                or not .5 < obj.posterior <= 1 or not 0 < obj.density_fraction < 1
                or type(obj.min_spots) is not int or obj.min_spots < 3):
            raise ValueError("Invalid PRISM30 calibration, layer band or gate support")
        return obj

    def geometry(self):
        return {k: list(v) if isinstance(v, tuple) else v
                for k, v in asdict(self).items()
                if k in ("gains", "blue_from_g", "min_total", "max_colour", "layer_band")}


def band_layers(score, band):
    """Both endpoints belong to the respective layer. Only the open gap abstains."""
    low, high = band
    return np.where(score <= low, 0, np.where(score >= high, 1, -1)).astype(np.int8)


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
    score = kept[:, 3] / colour[valid]
    if not np.isfinite(score).all():
        raise ValueError("Non-finite corrected colour ratio")
    # Preserve the operation order of the publication projection at gate edges.
    x = (kept[:, 1] - kept[:, 0]) / np.sqrt(2) / colour[valid]
    y = (kept[:, 2] / np.sqrt(2) - (kept[:, 1] + kept[:, 0]) / 2) / colour[valid]
    points = pd.DataFrame(kept, columns=PRISM_CHANNELS)
    points.insert(0, "index", raw["index"].to_numpy()[valid])
    points["CD_1"], points["CD_2"] = x, y
    points["layer_value"] = score
    points["G_layer"] = band_layers(score, settings.layer_band)
    # Zero is a neutral display category. A gap point may re-enter after editing.
    points["label"] = 0
    return points

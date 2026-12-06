"""Versioned acquisition metadata and display colours for PRISM channels."""

from pathlib import Path
import re

import numpy as np
import yaml


def load_acquisition_profile(path, *, content=None):
    """Load a reusable instrument and channel profile, independent of a run."""
    if content is None:
        content = Path(path).read_bytes()
    profile = yaml.safe_load(content.decode("utf-8-sig"))
    if not isinstance(profile, dict) or profile.get("schema") != "prism_acquisition_v1":
        raise ValueError("Expected acquisition schema prism_acquisition_v1")
    for key in ("id", "instrument", "optical_setup", "calibration_id", "channels"):
        if not profile.get(key):
            raise ValueError(f"Acquisition profile is missing {key}")
    if not isinstance(profile["instrument"], dict) or not profile["instrument"].get("model"):
        raise ValueError("Acquisition instrument requires a model")
    channels = profile["channels"]
    if not isinstance(channels, dict):
        raise ValueError("Acquisition channels must be a mapping")
    for name, channel in channels.items():
        if not re.fullmatch(r"chn[0-9]{2,}", name):
            raise ValueError(f"Invalid acquisition channel identifier {name!r}")
        required = {"fluorophore", "light_source", "filters"}
        if not isinstance(channel, dict) or not required.issubset(channel):
            raise ValueError(f"{name} requires fluorophore, light_source and filters")
        if "display_rgb" in channel and channel["display_rgb"] is not None:
            rgb = channel["display_rgb"]
            if not (isinstance(rgb, list) and len(rgb) == 3
                    and all(type(level) is int and 0 <= level <= 255 for level in rgb)):
                raise ValueError(f"{name}.display_rgb must be an sRGB byte triplet")
    return profile


def colorize_plane(image, profile, channel, limits):
    """Map a greyscale plane to the explicitly declared channel display colour."""
    rgb = profile["channels"][channel].get("display_rgb")
    if rgb is None:
        raise ValueError(f"Acquisition profile has no display colour for {channel}")
    lower, upper = limits
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError("Display limits must be finite and increasing")
    levels = np.clip((np.asarray(image, dtype=float) - lower) / (upper - lower), 0, 1)
    return np.rint(levels[..., None] * np.array(rgb)).astype(np.uint8)

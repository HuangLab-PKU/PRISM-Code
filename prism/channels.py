"""Canonical logical channel identifiers and raw readout-table parsing."""

from collections import Counter

import pandas as pd

PRISM_CHANNELS = ("chn01", "chn02", "chn03", "chn04")


def read_intensity_csv(path, **kwargs):
    """Fail before pandas can disguise duplicate headers with suffixes."""
    header = pd.read_csv(path, header=None, nrows=1, dtype=str, keep_default_na=False)
    counts = Counter(name.casefold() for name in header.iloc[0] if name)
    duplicates = [name for name, count in counts.items() if count > 1]
    if duplicates:
        raise ValueError(f"Duplicate intensity headers in {path}: {duplicates}")
    return pd.read_csv(path, **kwargs)


def require_prism_channels(columns):
    """Require the four logical channel identifiers in a normalized PRISM intensity table."""
    missing = [channel for channel in PRISM_CHANNELS if channel not in columns]
    if missing:
        raise ValueError(
            f"Missing canonical channels {missing}. Normalize legacy headers "
            "with readout_import.channels before calling."
        )

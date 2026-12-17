"""Density range must use the complete visible population, even for bright pixels."""
import base64
from types import SimpleNamespace

import numpy as np
import pytest

from prism.gating import density_counts


@pytest.mark.parametrize("width,height", [(4, 4), (5, 3)])
def test_density_values_preserve_counts_and_orientation(width, height):
    pixels = np.array([0] * 100000 + [width * height - 1, width - 1])
    workspace = SimpleNamespace(
        meta={"width_px": width, "height_px": height},
        raster_pixels=pixels,
        layer_rows=lambda layer, cuts: (np.arange(len(pixels) - 1), 1),
    )
    raster = density_counts(workspace, 0)
    counts = np.frombuffer(base64.b64decode(raster["counts"]), dtype="<u4")
    assert len(counts) == raster["width"] * raster["height"]
    assert counts[0] == 100000 and counts[-1] == 1
    assert counts.sum() == 100001

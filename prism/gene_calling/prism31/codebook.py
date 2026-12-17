"""PR31 physical slot grades; pure Cy3 is 31, never PRISM46 slot31."""
from prism.codebooks import DESIGNS

from ..prism46.codebook import (
    COLOR_GRADE, UNPRINTED, build_label_to_probe as _build, code_tag,
    display_name, grades_by_slot,
)

GLAYER = 2
PURE_G_PROBE = 31
PROBE_GRADES = dict(enumerate(DESIGNS[31].words(), 1))


def build_label_to_probe():
    return _build(glayer=2)

"""Publication slot numbering for the single-round PRISM designs."""

import argparse
import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path


# One-based permutations of the lexicographic (Ye, B, R) simplex. The six
# inner points of the 21-word grid are NOT a second perimeter walk.
# Source: publication-NBT-tag, scripts/gene_calling_1_preprocess.py, reorder().
ORDER = {
    4: (1, 6, 10, 13, 15, 14, 12, 9, 5, 4, 3, 2, 7, 11, 8),
    5: (1, 7, 12, 16, 19, 21, 20, 18, 15, 11, 6, 5, 4, 3, 2,
        8, 13, 9, 17, 14, 10),
}
FIELDS = ("gene", "chn03", "chn01", "chn04", "chn02")


@dataclass(frozen=True)
class Design:
    colour_sum: int
    layers: int
    pure: bool = False

    @property
    def grid_size(self) -> int:
        return self.layers * len(ORDER[self.colour_sum])

    @property
    def slots(self) -> int:
        return self.grid_size + int(self.pure)

    @property
    def review_profile(self) -> str:
        return f"prism{self.slots}_review_v1"

    @property
    def calibration_id(self) -> str:
        suffix = "run_calibrated" if self.pure else "raw_identity"
        return f"prism{self.slots}_{suffix}_v1"

    def words(self) -> list[tuple[int, int, int, int]]:
        """Return physical (R, Ye, G, B) grades in slot order."""
        colours = colour_grid(self.colour_sum)
        rows = [(r, y, g, b) for g in range(self.layers) for y, b, r in colours]
        if self.pure:
            rows.append((0, 0, self.layers - 1, 0))
        return rows


def colour_grid(total: int) -> list[tuple[int, int, int]]:
    """Return (Ye, B, R) within each layer."""
    grid = [v for v in product(range(total + 1), repeat=3) if sum(v) == total]
    return [grid[i - 1] for i in ORDER[total]]


DESIGNS = {
    spec.slots: spec
    for total, layers in ((4, 2), (4, 3), (5, 3))
    for spec in (Design(total, layers), Design(total, layers, pure=True))
}


def colour_triplets(color_grade: int) -> list[tuple[int, int, int]]:
    """R, Ye, B in publication order, or the generic spiral for other grades."""
    total = color_grade - 1
    if total in ORDER:
        return [(red, yellow, blue) for yellow, blue, red in colour_grid(total)]
    # Preserve the generic classifier's inward walk on non-PRISM grids.
    result = []
    for inset in range(total // 3 + 1):
        edge = total - 3 * inset
        if edge == 0:
            result.append((inset, inset, inset))
            break
        for axis in range(3):
            for step in range(edge):
                point = [inset, inset, inset]
                point[axis] += edge - step
                point[(axis + 1) % 3] += step
                result.append(tuple(point))
    return result


def write_codebook(size: int, path: Path) -> None:
    """Write a new grade CSV without replacing an existing calibration."""
    words = DESIGNS[size].words()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for i, grades in enumerate(words, 1):
            writer.writerow((f"PRISM_{i:02d}", *grades))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=DESIGNS, type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_codebook(args.size, args.output)

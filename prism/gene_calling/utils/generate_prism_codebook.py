"""Generate PoSTcode ratios in PRISM30 publication order.

The colour triplet is R, Ye, B (chn03, chn01, chn02). The layer is chn04.
The separate Pure_Cy3 class is specific to the optional backend.
"""

import csv
from pathlib import Path
from typing import List, Tuple, Optional


def ring_spiral_order_unified(color_grade: int) -> List[Tuple[int, int, int]]:
    """
    Generate ring-spiral triplet indices in colour order (R, Ye, B).
    
    This is the same logic as in gmm_method.py but extracted for codebook generation.
    
    Args:
        color_grade: Number of grading levels (5 for PRISM30)
    
    Returns:
        List of (i1, i2, i4) tuples representing color combinations
    """
    S = color_grade - 1
    order = []
    for r in range(0, S + 1):
        S_prime = S - 3 * r
        if S_prime < 0:
            break
        ring_points = []
        if S_prime == 0:
            ring_points.append((0, 0, 0))
        else:
            edge_AB = [(S_prime - t, t, 0) for t in range(0, S_prime + 1)]  # R -> Ye
            edge_BC = [(0, S_prime - t, t) for t in range(0, S_prime + 1)]  # Ye -> B
            edge_CA = [(t, 0, S_prime - t) for t in range(0, S_prime + 1)]  # B -> R
            seq = edge_AB + edge_BC + edge_CA
            seen = set()
            for p in seq:
                if p not in seen:
                    seen.add(p)
                    ring_points.append(p)
        ring_points_orig = [(a + r, b + r, c + r) for (a, b, c) in ring_points]
        order.extend(ring_points_orig)
    
    # Filter to valid combinations: sum == (color_grade - 1) and all values in range
    order = [
        t for t in order 
        if sum(t) == (color_grade - 1) and all(0 <= v <= (color_grade - 1) for v in t)
    ]
    
    # Remove duplicates
    out, seen = [], set()
    for t in order:
        if t not in seen:
            seen.add(t)
            out.append(t)
    
    return out


def indices_to_ratios(indices: Tuple[int, int, int]) -> Tuple[float, float, float]:
    """
    Convert color indices to normalized ratios (R/A, Ye/A, B/A).
    
    Args:
        indices: (i1, i2, i4) tuple representing color channel indices
    
    Returns:
        (R/A, Ye/A, B/A) normalized ratios that sum to 1
    """
    i1, i2, i4 = indices
    total = i1 + i2 + i4
    if total == 0:
        # Edge case: all zeros, return equal distribution
        return (1/3, 1/3, 1/3)
    return (i1 / total, i2 / total, i4 / total)


def generate_prism30_codebook(
    output_path: Optional[Path] = None,
    gene_name_prefix: str = "PRISM",
) -> List[dict]:
    """Build the PoSTcode ratio table in publication slot order.

    The first 30 rows follow the PRISM30 grade table. The optional backend
    represents G as a binary state and adds its own pure-Cy3 class at the end.
    """
    colours = ring_spiral_order_unified(5)
    if len(colours) != 15:
        raise ValueError("PRISM30 requires 15 colour words per layer")
    rows = []
    for layer in (0, 1):
        for colour in colours:
            red, yellow, blue = indices_to_ratios(colour)
            rows.append({
                "Gene": f"{gene_name_prefix}_{len(rows) + 1}",
                "chn03/A": red,
                "chn01/A": yellow,
                "chn04/A": float(layer),
                "chn02/A": blue,
                "log10_sum": 1.0,
            })
    rows.append({
        "Gene": "Pure_Cy3",
        "chn03/A": 0.0,
        "chn01/A": 0.0,
        "chn04/A": 1.0,
        "chn02/A": 0.0,
        "log10_sum": 1.0,
    })
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[2] / "configs/codebooks/prism30_codebook.csv"
    generate_prism30_codebook(path)

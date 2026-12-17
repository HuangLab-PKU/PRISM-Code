"""Slot identities from publication-NBT-tag, not inferred from CSV row numbers."""

import csv
from pathlib import Path

from prism.gene_calling.utils.generate_prism_codebook import generate_prism30_codebook

ROOT = Path(__file__).resolve().parents[1]
BOOKS = ROOT / "configs/codebooks"

# R, Ye, B. The three corner probes are 1, 5 and 9; 13–15 form the inner triangle.
PUBLISHED = (
    (4, 0, 0), (3, 1, 0), (2, 2, 0), (1, 3, 0),
    (0, 4, 0), (0, 3, 1), (0, 2, 2), (0, 1, 3),
    (0, 0, 4), (1, 0, 3), (2, 0, 2), (3, 0, 1),
    (2, 1, 1), (1, 2, 1), (1, 1, 2),
)


def grade_words(path):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["gene"] for r in rows] == [f"PRISM_{i:02d}" for i in range(1, 31)]
    return [
        tuple(int(r[key]) for key in ("chn03", "chn01", "chn02", "chn04"))
        for r in rows
    ]


def test_published_order_and_legacy_replay():
    current = grade_words(BOOKS / "prism30.csv")
    assert current == [(*rgb, layer) for layer in (0, 1) for rgb in PUBLISHED]
    previous = grade_words(BOOKS / "legacy/prism30_rowwise.csv")
    assert sorted(current) == sorted(previous)
    assert previous[14] == current[8] and previous[29] == current[23]
    assert sum(a != b for a, b in zip(current, previous)) == 20


def test_postcode_uses_the_same_probe_numbers(tmp_path):
    bundled = ROOT / "prism/configs/codebooks/prism30_codebook.csv"
    output = tmp_path / "ratios.csv"
    rows = generate_prism30_codebook(output)
    assert output.read_text() == bundled.read_text()
    assert len(rows) == 31 and rows[-1]["Gene"] == "Pure_Cy3"
    for i, row in enumerate(rows[:30]):
        assert row["Gene"] == f"PRISM_{i + 1}"
        assert row["chn04/A"] == i // 15
        colour = tuple(row[c] * 4 for c in ("chn03/A", "chn01/A", "chn02/A"))
        assert colour == PUBLISHED[i % 15]

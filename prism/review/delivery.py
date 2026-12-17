"""Independent reviewed outputs. Never replace a source run or existing review."""

from collections import Counter
import hashlib
import json

import pandas as pd
import yaml

from prism.gating import GateWorkspace, MAX_GATE_BYTES, digest, implementation_fingerprint
from prism.qc import codebook_figures, generate_gene_calling_qc, require_qc_artifacts

from . import contract
from .plots import comparison


def publish_counts(ctx, calls, directory, count_dir, mode):
    """Write the same count and QC products for provisional and reviewed calls."""
    counts = Counter(calls.probe)
    rows = [{"probe": p, "gene": gene, "class": ctx.classes[p], "n_spots": counts[p]}
            for p, gene in sorted(ctx.panel.items())]
    pd.DataFrame(rows).to_csv(count_dir / "gene_counts.csv", index=False)
    summary = {
        "n_detected": len(calls), "n_calls_total": len(calls) - counts[0],
        "n_other": counts[0], "mode": mode,
        "reason_counts": calls.call_source.value_counts().to_dict(),
    }
    (directory / "calling_summary.yaml").write_text(yaml.safe_dump(summary), encoding="utf-8")
    codebook_figures.panel_figures(calls, ctx.panel, directory / "figures")
    generate_gene_calling_qc(
        calls, directory, ctx.run_id, detected_spots=len(calls),
        features=list(ctx.panel.values()), excluded_features=["Other", "-"],
    )
    return summary


def finalize(ctx, gates_path, directory):
    """Accept an explicitly selected document. Only a final receipt marks completion."""
    if not ctx.review:
        raise ValueError("Finalization requires a PRISM30 review run")
    if directory.exists():
        raise FileExistsError(directory)
    with gates_path.open("rb") as stream:
        data = stream.read(MAX_GATE_BYTES + 1)
    if len(data) > MAX_GATE_BYTES:
        raise ValueError("Gate document is too large")
    document = json.loads(data)
    workspace = GateWorkspace(ctx, load_baseline=False)
    result = workspace.assignments(document)
    calls = workspace.mapping(document, result)
    if not result[0].any():
        raise ValueError("No visible spots match the selected gates")
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "figures").mkdir()
    (directory / "gates.json").write_bytes(data)
    csv = directory / "mapping_manual.csv"
    calls.to_csv(csv, index=False)
    comparison(workspace, document, result[0], directory / "figures", reviewed=True)
    summary = publish_counts(ctx, calls, directory, directory, "reviewed")
    require_qc_artifacts(directory, "gene_calling")
    workspace.ensure_current()
    receipt = {
        "schema": "prism_reviewed_v1", "status": "REVIEWED_EXPORT",
        "run_id": ctx.run_id, "source": workspace.source,
        "gates_sha256": hashlib.sha256(data).hexdigest(), "mapping_sha256": digest(csv),
        "implementation_sha256": implementation_fingerprint(),
        "gate_counts": result[1], "counts": summary, "biological_specificity_validated": False,
    }
    contract.write_json(directory / "validation.json", receipt)
    print(f"REVIEWED_EXPORT: {csv}")

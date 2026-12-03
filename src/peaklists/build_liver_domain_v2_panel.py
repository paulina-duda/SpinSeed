#!/usr/bin/env python3
"""Build a liver-domain panel with target and unlabeled nuisance components."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BASE_PANEL = ROOT / "data/metabolites_lists/liver_simulation_panel.tsv"
GLOBAL_SPINBASE = ROOT / "data/spinbase/spinbase_1h.json"
CSF_SPINBASE = ROOT / "data/spinbase/spinbase_hmdb_csf_detected_1h.json"
SERUM_SPINBASE = ROOT / "data/spinbase/spinbase_hmdb_serum_detected_1h.json"
OUTPUT = ROOT / "data/metabolites_lists/liver_simulation_panel_v2.tsv"


TARGET_PROBABILITY = {
    "core": 0.85,
    "curated": 0.75,
    "high": 0.40,
    "medium": 0.15,
    "lipid_bile": 0.04,
    "xenobiotic": 0.01,
    "noise": 0.005,
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def spinbase_by_id(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return {
        str(item.get("hmdb_id") or "").strip().upper(): item
        for item in data.get("metabolites") or []
        if str(item.get("hmdb_id") or "").strip() and item.get("signals")
    }


def main() -> None:
    base_rows = read_tsv(BASE_PANEL)
    global_spinbase = spinbase_by_id(GLOBAL_SPINBASE)
    csf_ids = set(spinbase_by_id(CSF_SPINBASE))
    serum_ids = set(spinbase_by_id(SERUM_SPINBASE))
    liver_ids = {str(row["hmdb_id"]).upper() for row in base_rows}

    rows: list[dict[str, str]] = []
    for row in base_rows:
        panel = str(row.get("panel") or "noise")
        out = dict(row)
        out["presence_prob"] = f"{TARGET_PROBABILITY.get(panel, 0.05):.6g}"
        out["component_role"] = "target"
        out["supervision"] = "target"
        out["concentration_distribution"] = "log_uniform"
        out["evidence_tier"] = "hmdb_liver" if "hmdb_liver_tissue_location" in out.get("panel_sources", "") else "curated_liver"
        rows.append(out)

    # These have real 1H peaklists and were detected in a nearby biofluid, but
    # lack a liver annotation.  They increase chemical realism without becoming
    # positive liver target labels.
    for hmdb_id in sorted((csf_ids | serum_ids) - liver_ids):
        item = global_spinbase.get(hmdb_id)
        if item is None:
            continue
        sources = []
        if hmdb_id in csf_ids:
            sources.append("hmdb_csf_detected")
        if hmdb_id in serum_ids:
            sources.append("hmdb_serum_detected")
        rows.append(
            {
                "hmdb_id": hmdb_id,
                "name": str(item.get("name") or hmdb_id),
                "min_μM": "0.05",
                "max_μM": "20",
                "presence_prob": "0.025",
                "panel": "known_nuisance",
                "panel_sources": ";".join(sources + ["global_spinbase_1h"]),
                "value_source": "domain_v2_low_intensity_cross_biofluid_prior",
                "anchor": "",
                "shift_ppm": "",
                "smiles": "",
                "preferred_solvent": "",
                "spinbase_signal_count": str(len(item.get("signals") or [])),
                "component_role": "known_nuisance",
                "supervision": "unknown",
                "concentration_distribution": "log_uniform",
                "evidence_tier": "cross_biofluid_candidate",
            }
        )

    fields = [
        "hmdb_id", "name", "min_μM", "max_μM", "presence_prob", "panel",
        "panel_sources", "value_source", "anchor", "shift_ppm", "smiles",
        "preferred_solvent", "spinbase_signal_count", "component_role",
        "supervision", "concentration_distribution", "evidence_tier",
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    target_count = sum(row["component_role"] == "target" for row in rows)
    nuisance_count = len(rows) - target_count
    print(f"[OK] wrote {len(rows)} rows to {OUTPUT}")
    print(f"[INFO] target={target_count} known_nuisance={nuisance_count}")


if __name__ == "__main__":
    main()

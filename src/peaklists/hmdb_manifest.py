"""Helpers for preserving HMDB ID/name/SMILES manifests in derived SpinBases."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinforge_paths import DATA_ROOT


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = DATA_ROOT / "hmdb/metabolites_solvent.tsv"


def read_metabolite_metadata(path: Path = DEFAULT_METADATA) -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    if not path.is_file():
        return metadata
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            hmdb_id = str(row.get("hmdb_id") or "").strip().upper()
            if not hmdb_id:
                continue
            metadata[hmdb_id] = {
                "hmdb_id": hmdb_id,
                "name": str(row.get("name") or "").strip(),
                "smiles": str(row.get("smiles") or "").strip(),
                "preferred_solvent": str(row.get("preferred_solvent") or "").strip(),
            }
    return metadata


def metabolite_manifest(
    hmdb_ids: set[str],
    spinbase: dict,
    metadata_path: Path = DEFAULT_METADATA,
) -> list[dict]:
    metadata = read_metabolite_metadata(metadata_path)
    spinbase_by_id = {
        str(entry.get("hmdb_id") or "").strip().upper(): entry
        for entry in spinbase.get("metabolites", [])
        if str(entry.get("hmdb_id") or "").strip()
    }
    out: list[dict] = []
    for hmdb_id in sorted(str(item).strip().upper() for item in hmdb_ids if str(item).strip()):
        spinbase_entry = spinbase_by_id.get(hmdb_id)
        meta = dict(metadata.get(hmdb_id, {"hmdb_id": hmdb_id}))
        if spinbase_entry:
            meta["name"] = str(spinbase_entry.get("name") or meta.get("name") or "").strip()
        meta.setdefault("name", "")
        meta.setdefault("smiles", "")
        meta.setdefault("preferred_solvent", "")
        meta["has_1h_spinbase"] = bool(spinbase_entry)
        meta["spinbase_signal_count"] = int(len((spinbase_entry or {}).get("signals", []) or []))
        out.append(meta)
    return out

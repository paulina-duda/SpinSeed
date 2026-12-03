#!/usr/bin/env python3
"""Build a 1H SpinBase filtered to metabolites detected in CSF by HMDB."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from hmdb_manifest import DEFAULT_METADATA, metabolite_manifest


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONCENTRATIONS = ROOT / "src/hmdb_data_parsers/old/hmdb_concentrations.tsv"
DEFAULT_SPINBASE = ROOT / "data/spinbase/spinbase_1h.json"
DEFAULT_CURATED_SPINBASE = ROOT / "data/spinbase/spinbase_csf_1h.json"
DEFAULT_OUTPUT = ROOT / "data/spinbase/spinbase_hmdb_csf_detected_1h.json"


def read_csf_detected_ids(path: Path) -> set[str]:
    detected: set[str] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            biospecimen = (row.get("biospecimen") or "").strip().lower()
            value = (row.get("concentration_value") or "").strip()
            hmdb_id = (row.get("hmdb_id") or "").strip().upper()
            if (
                hmdb_id
                and value
                and ("cerebrospinal" in biospecimen or "csf" in biospecimen)
            ):
                detected.add(hmdb_id)
    return detected


def build_spinbase(
    source_path: Path,
    curated_source_path: Path,
    concentration_path: Path,
    metadata_path: Path,
    output_path: Path,
) -> tuple[int, int, int]:
    with source_path.open(encoding="utf-8") as handle:
        source = json.load(handle)
    with curated_source_path.open(encoding="utf-8") as handle:
        curated_source = json.load(handle)

    detected_ids = read_csf_detected_ids(concentration_path)
    curated_by_id = {
        (entry.get("hmdb_id") or "").strip().upper(): entry
        for entry in curated_source.get("metabolites", [])
        if (entry.get("hmdb_id") or "").strip()
    }
    metabolites = [
        curated_by_id.get((entry.get("hmdb_id") or "").strip().upper(), entry)
        for entry in source.get("metabolites", [])
        if (entry.get("hmdb_id") or "").strip().upper() in detected_ids
    ]
    curated_count = sum(
        1
        for entry in metabolites
        if (entry.get("hmdb_id") or "").strip().upper() in curated_by_id
    )

    tsp_standards = [
        entry
        for entry in curated_source.get("standards", [])
        if (entry.get("alias") or "").strip().upper() == "TSP-D4"
    ]
    output = {
        "metabolites": metabolites,
        "standards": tsp_standards,
        "source_metadata": {
            "kind": "biospecimen_concentration",
            "biospecimen": "Cerebrospinal Fluid (CSF)",
            "source": str(concentration_path),
            "detected_metabolite_count": int(len(detected_ids)),
            "spinbase_metabolite_count": int(len(metabolites)),
            "curated_spinbase_metabolite_count": int(curated_count),
        },
        "all_detected_metabolites": metabolite_manifest(detected_ids, source, metadata_path),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return len(detected_ids), len(metabolites), curated_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter spinbase_1h.json to metabolites with at least one non-empty "
            "HMDB concentration record for cerebrospinal fluid."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SPINBASE)
    parser.add_argument("--curated-source", type=Path, default=DEFAULT_CURATED_SPINBASE)
    parser.add_argument("--concentrations", type=Path, default=DEFAULT_CONCENTRATIONS)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detected_count, exported_count, curated_count = build_spinbase(
        source_path=args.source,
        curated_source_path=args.curated_source,
        concentration_path=args.concentrations,
        metadata_path=args.metadata,
        output_path=args.output,
    )
    print(f"HMDB metabolites detected in CSF: {detected_count}")
    print(f"Metabolites with available 1H SpinBase entries: {exported_count}")
    print(f"Curated CSF entries preserved: {curated_count}")
    print(f"Written: {args.output}")


if __name__ == "__main__":
    main()

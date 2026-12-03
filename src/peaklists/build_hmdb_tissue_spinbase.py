#!/usr/bin/env python3
"""Build a 1H SpinBase filtered by HMDB location annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hmdb_manifest import DEFAULT_METADATA, metabolite_manifest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCATIONS = ROOT / "src/hmdb_data_parsers/old/hmdb_locations.json"
DEFAULT_SPINBASE = ROOT / "data/spinbase/spinbase_1h.json"
DEFAULT_OUTPUT = ROOT / "data/spinbase/spinbase_hmdb_liver_tissue_1h.json"


def _norm(value: str) -> str:
    return str(value).strip().lower()


def read_location_ids(path: Path, *, kind: str, location: str) -> set[str]:
    kind = _norm(kind)
    location_norm = _norm(location)
    if kind not in {"tissue", "biospecimen"}:
        raise ValueError("kind must be 'tissue' or 'biospecimen'")
    if not location_norm:
        raise ValueError("location must be non-empty")

    with path.open(encoding="utf-8") as handle:
        locations = json.load(handle)

    matched: set[str] = set()
    key = "tissue_locations" if kind == "tissue" else "biospecimen_locations"
    for hmdb_id, entry in locations.items():
        values = entry.get(key) or []
        if any(_norm(item) == location_norm for item in values):
            matched.add(str(hmdb_id).strip().upper())
    return matched


def build_spinbase(
    source_path: Path,
    locations_path: Path,
    metadata_path: Path,
    kind: str,
    location: str,
    output_path: Path,
) -> tuple[int, int]:
    with source_path.open(encoding="utf-8") as handle:
        source = json.load(handle)

    location_ids = read_location_ids(locations_path, kind=kind, location=location)
    metabolites = [
        entry
        for entry in source.get("metabolites", [])
        if (entry.get("hmdb_id") or "").strip().upper() in location_ids
    ]
    tsp_standards = [
        entry
        for entry in source.get("standards", [])
        if (entry.get("alias") or "").strip().upper() == "TSP-D4"
    ]
    manifest = metabolite_manifest(location_ids, source, metadata_path)

    output = {
        "metabolites": metabolites,
        "standards": tsp_standards,
        "location_metadata": {
            "kind": str(kind),
            "location": str(location),
            "source": str(locations_path),
            "all_location_metabolite_count": int(len(location_ids)),
            "spinbase_metabolite_count": int(len(metabolites)),
        },
        "all_location_metabolites": manifest,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return len(location_ids), len(metabolites)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter spinbase_1h.json to metabolites whose HMDB location "
            "annotations contain the requested tissue or biospecimen. This uses "
            "location annotations, not quantitative concentration records."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SPINBASE)
    parser.add_argument("--locations", type=Path, default=DEFAULT_LOCATIONS)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--kind", choices=["tissue", "biospecimen"], default="tissue")
    parser.add_argument("--tissue", default="Liver")
    parser.add_argument("--location", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    location = args.location if args.location is not None else args.tissue
    location_count, exported_count = build_spinbase(
        source_path=args.source,
        locations_path=args.locations,
        metadata_path=args.metadata,
        kind=args.kind,
        location=location,
        output_path=args.output,
    )
    print(f"HMDB metabolites annotated with {args.kind} '{location}': {location_count}")
    print(f"Metabolites with available 1H SpinBase entries: {exported_count}")
    print(f"Written: {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Extract pKa-related metadata from HMDB metabolites XML into TSV."""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinforge_paths import DATA_ROOT


@dataclass
class PkaProperty:
    kind: str
    value: str
    source: str


def local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def child_text(element: ET.Element, child_name: str) -> str:
    for child in element:
        if local_name(child.tag) == child_name:
            return (child.text or "").strip()
    return ""


def collect_pka_properties(metabolite: ET.Element) -> list[PkaProperty]:
    properties: list[PkaProperty] = []
    for node in metabolite.iter():
        if local_name(node.tag) != "property":
            continue

        kind = child_text(node, "kind")
        if not kind or "pka" not in kind.lower():
            continue

        value = child_text(node, "value")
        source = child_text(node, "source")
        properties.append(PkaProperty(kind=kind, value=value, source=source))
    return properties


def pick_strongest(properties: list[PkaProperty], target: str) -> str:
    target_l = target.lower()
    for prop in properties:
        kind_l = prop.kind.lower()
        if "strongest" in kind_l and target_l in kind_l:
            return prop.value
    for prop in properties:
        if target_l in prop.kind.lower():
            return prop.value
    return ""


def parse_hmdb_pka(xml_path: Path) -> tuple[list[dict[str, str]], int]:
    rows: list[dict[str, str]] = []
    metabolite_count = 0

    context = ET.iterparse(xml_path, events=("end",))
    for _, elem in context:
        if local_name(elem.tag) != "metabolite":
            continue

        metabolite_count += 1
        hmdb_id = child_text(elem, "accession")
        name = child_text(elem, "name")
        properties = collect_pka_properties(elem)

        if properties:
            strongest_acidic = pick_strongest(properties, "acid")
            strongest_basic = pick_strongest(properties, "basic")
            raw = [
                {"kind": p.kind, "value": p.value, "source": p.source}
                for p in properties
            ]
            rows.append(
                {
                    "hmdb_id": hmdb_id,
                    "name": name,
                    "pka_strongest_acidic": strongest_acidic,
                    "pka_strongest_basic": strongest_basic,
                    "pka_entries_count": str(len(properties)),
                    "pka_kinds": "; ".join(p.kind for p in properties),
                    "pka_values": "; ".join(p.value for p in properties if p.value),
                    "pka_entries_json": json.dumps(raw, ensure_ascii=False),
                }
            )

        elem.clear()

    return rows, metabolite_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract pKa-related fields from hmdb_metabolites.xml to TSV."
    )
    parser.add_argument(
        "--xml",
        type=Path,
        default=DATA_ROOT / "hmdb/hmdb_metabolites.xml",
        help="Path to HMDB metabolites XML.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DATA_ROOT / "hmdb/hmdb_pka.tsv",
        help="Output TSV path.",
    )
    args = parser.parse_args()

    rows, metabolite_count = parse_hmdb_pka(args.xml)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "hmdb_id",
        "name",
        "pka_strongest_acidic",
        "pka_strongest_basic",
        "pka_entries_count",
        "pka_kinds",
        "pka_values",
        "pka_entries_json",
    ]
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"[INFO] Parsed {metabolite_count} metabolites, found pKa data for {len(rows)} metabolites."
    )
    print(f"[INFO] Wrote: {args.out}")


if __name__ == "__main__":
    main()

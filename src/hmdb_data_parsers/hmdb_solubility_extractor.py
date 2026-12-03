#!/usr/bin/env python3
"""Extract solvent-selection metadata from the HMDB metabolites XML file."""

from __future__ import annotations

import argparse
import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinforge_paths import DATA_ROOT


VALUE_RE = re.compile(
    r"^\s*(?P<qualifier>[<>]=?)?\s*"
    r"(?P<value>[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*"
    r"(?P<unit>mg/mL|mg/L|g/L|g/kg)?",
    re.IGNORECASE,
)


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child_text(element: ET.Element, child_name: str) -> str:
    for child in element:
        if local_name(child.tag) == child_name:
            return (child.text or "").strip()
    return ""


def parse_numeric_value(raw_value: str) -> tuple[float | None, str, str]:
    normalized = re.sub(r"(?<=\d),(?=\d)", ".", raw_value or "")
    match = VALUE_RE.match(normalized)
    if not match:
        return None, "", ""
    try:
        value = float(match.group("value"))
    except (TypeError, ValueError):
        return None, "", ""
    qualifier = (match.group("qualifier") or "").strip()
    unit = (match.group("unit") or "").strip().lower()
    return value, unit, qualifier


def to_mg_per_ml(value: float, unit: str) -> float | None:
    unit = unit.strip().lower()
    if unit in {"mg/ml", "g/l", "g/kg"}:
        return value
    if unit == "mg/l":
        return value / 1000.0
    return None


def preferred_solvent(
    water_sol_mg_ml: float | None,
    logp: float | None,
) -> str:
    """Apply the operational solvent-selection rule used by SpinBase."""
    if water_sol_mg_ml is not None:
        if water_sol_mg_ml >= 1.0:
            return "water"
        if water_sol_mg_ml < 0.1:
            return "organic"
    if logp is not None:
        if logp < 1.0:
            return "water"
        if logp > 3.0:
            return "organic"
    return "unknown"


def extract_properties(metabolite: ET.Element) -> dict[str, str | float | None]:
    properties: dict[str, list[tuple[str, str, str]]] = {
        "experimental": [],
        "predicted": [],
    }
    for group in metabolite:
        group_name = local_name(group.tag)
        if group_name not in {"experimental_properties", "predicted_properties"}:
            continue
        source_type = "experimental" if group_name.startswith("experimental") else "predicted"
        for node in group:
            if local_name(node.tag) != "property":
                continue
            properties[source_type].append(
                (
                    child_text(node, "kind").strip().lower(),
                    child_text(node, "value"),
                    child_text(node, "source"),
                )
            )

    solubility_property = None
    for source_type, accepted_kinds in (
        ("experimental", {"water_solubility", "solubility"}),
        ("predicted", {"water_solubility", "solubility"}),
    ):
        for kind, value, source in properties[source_type]:
            if kind not in accepted_kinds:
                continue
            parsed_value, parsed_unit, parsed_qualifier = parse_numeric_value(value)
            if parsed_value is None or to_mg_per_ml(parsed_value, parsed_unit) is None:
                continue
            solubility_property = (
                parsed_value,
                parsed_unit,
                parsed_qualifier,
                source_type,
            )
            break
        if solubility_property is not None:
            break

    water_value = None
    water_unit = ""
    water_qualifier = ""
    water_mg_ml = None
    water_source = ""
    if solubility_property is not None:
        water_value, water_unit, water_qualifier, water_source = solubility_property
        water_mg_ml = to_mg_per_ml(water_value, water_unit)

    logp = None
    logp_source = ""
    for source_type in ("experimental", "predicted"):
        for kind, value, _ in properties[source_type]:
            if kind != "logp":
                continue
            parsed_logp, _, _ = parse_numeric_value(value)
            if parsed_logp is None:
                continue
            logp = parsed_logp
            logp_source = source_type
            break
        if logp is not None:
            break

    return {
        "water_sol_value": water_value,
        "water_sol_unit": water_unit,
        "water_sol_qualifier": water_qualifier,
        "water_sol_mg_ml": water_mg_ml,
        "water_sol_source": water_source,
        "logp": logp,
        "logp_source": logp_source,
        "preferred_solvent": preferred_solvent(water_mg_ml, logp),
    }


def iter_hmdb_rows(xml_path: Path):
    context = ET.iterparse(xml_path, events=("end",))
    for _, element in context:
        if local_name(element.tag) != "metabolite":
            continue
        properties = extract_properties(element)
        yield {
            "hmdb_id": child_text(element, "accession"),
            "name": child_text(element, "name"),
            **properties,
            "smiles": child_text(element, "smiles"),
        }
        element.clear()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract HMDB water solubility, logP and preferred solvent."
    )
    parser.add_argument(
        "--xml",
        type=Path,
        default=DATA_ROOT / "hmdb/hmdb_metabolites.xml",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DATA_ROOT / "hmdb/metabolites_solvent.tsv",
    )
    args = parser.parse_args()

    fieldnames = [
        "hmdb_id",
        "name",
        "water_sol_value",
        "water_sol_unit",
        "water_sol_qualifier",
        "water_sol_mg_ml",
        "water_sol_source",
        "logp",
        "logp_source",
        "smiles",
        "preferred_solvent",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.out.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in iter_hmdb_rows(args.xml):
            writer.writerow(row)
            count += 1

    print(f"[INFO] Wrote {count} metabolite records to {args.out}")


if __name__ == "__main__":
    main()

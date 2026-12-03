#!/usr/bin/env python3
"""Audit HMDB normal concentration rows extracted from the XML cache."""

from __future__ import annotations

import argparse
import csv
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinforge_paths import DATA_ROOT


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def child_text(element: ET.Element, child_name: str) -> str:
    for child in element:
        if local_name(child.tag) == child_name:
            return (child.text or "").strip()
    return ""


def iter_xml_concentrations(xml_path: Path):
    for _event, element in ET.iterparse(xml_path, events=("end",)):
        if local_name(element.tag) != "metabolite":
            continue
        hmdb_id = child_text(element, "accession")
        for child in element:
            if local_name(child.tag) != "normal_concentrations":
                continue
            for concentration in child:
                if local_name(concentration.tag) != "concentration":
                    continue
                yield {
                    "hmdb_id": hmdb_id,
                    "biospecimen": child_text(concentration, "biospecimen"),
                    "concentration_value": child_text(concentration, "concentration_value"),
                    "concentration_units": child_text(concentration, "concentration_units"),
                    "subject_age": child_text(concentration, "subject_age"),
                    "subject_sex": child_text(concentration, "subject_sex"),
                    "subject_condition": child_text(concentration, "subject_condition"),
                }
        element.clear()


def row_key(row: dict) -> tuple[str, ...]:
    return (
        str(row.get("hmdb_id") or "").strip(),
        str(row.get("biospecimen") or "").strip(),
        str(row.get("concentration_value") or "").strip(),
        str(row.get("concentration_units") or "").strip(),
        str(row.get("subject_age") or "").strip(),
        str(row.get("subject_sex") or "").strip(),
        str(row.get("subject_condition") or "").strip(),
    )


def audit(xml_path: Path, tsv_path: Path, mismatch_limit: int) -> int:
    with tsv_path.open(encoding="utf-8", newline="") as handle:
        tsv_rows = list(csv.DictReader(handle, delimiter="\t"))

    tsv_counts = Counter((row.get("biospecimen") or "").strip() for row in tsv_rows)
    tsv_value_rows = sum(bool((row.get("concentration_value") or "").strip()) for row in tsv_rows)
    tsv_liver_rows = [
        row for row in tsv_rows if "liver" in (row.get("biospecimen") or "").strip().lower()
    ]

    xml_counts: Counter[str] = Counter()
    xml_row_counts: Counter[tuple[str, ...]] = Counter()
    xml_total = 0
    xml_value_rows = 0
    xml_liver_rows: list[dict] = []
    mismatches: list[tuple[int, tuple[str, ...] | None, tuple[str, ...] | None]] = []

    tsv_iter = iter(tsv_rows)
    for xml_total, xml_row in enumerate(iter_xml_concentrations(xml_path), start=1):
        biospecimen = (xml_row.get("biospecimen") or "").strip()
        xml_counts[biospecimen] += 1
        if (xml_row.get("concentration_value") or "").strip():
            xml_value_rows += 1
        if "liver" in biospecimen.lower():
            xml_liver_rows.append(xml_row)
        xml_row_counts[row_key(xml_row)] += 1
        try:
            tsv_row = next(tsv_iter)
        except StopIteration:
            if len(mismatches) < mismatch_limit:
                mismatches.append((xml_total, row_key(xml_row), None))
            continue
        if row_key(xml_row) != row_key(tsv_row) and len(mismatches) < mismatch_limit:
            mismatches.append((xml_total, row_key(xml_row), row_key(tsv_row)))

    extra_tsv_rows = list(tsv_iter)
    if extra_tsv_rows and len(mismatches) < mismatch_limit:
        mismatches.append((xml_total + 1, None, row_key(extra_tsv_rows[0])))

    print(f"xml_concentration_rows={xml_total}")
    print(f"tsv_concentration_rows={len(tsv_rows)}")
    print(f"xml_rows_with_value={xml_value_rows}")
    print(f"tsv_rows_with_value={tsv_value_rows}")
    print(f"xml_liver_biospecimen_rows={len(xml_liver_rows)}")
    print(f"tsv_liver_biospecimen_rows={len(tsv_liver_rows)}")
    print(f"row_key_mismatches={len(mismatches)}")
    if mismatches:
        for idx, xml_key, tsv_key in mismatches:
            print(f"mismatch_at={idx}")
            print(f"  xml={xml_key}")
            print(f"  tsv={tsv_key}")

    tsv_row_counts = Counter(row_key(row) for row in tsv_rows)
    missing_from_tsv = xml_row_counts - tsv_row_counts
    extra_in_tsv = tsv_row_counts - xml_row_counts
    print(f"row_multiset_missing_from_tsv={sum(missing_from_tsv.values())}")
    print(f"row_multiset_extra_in_tsv={sum(extra_in_tsv.values())}")
    for label, counter in (
        ("missing_from_tsv", missing_from_tsv),
        ("extra_in_tsv", extra_in_tsv),
    ):
        for idx, (key, count) in enumerate(counter.items()):
            if idx >= mismatch_limit:
                break
            print(f"{label}\tcount={count}\t{key}")

    print("biospecimen_counts_xml")
    for biospecimen, count in sorted(xml_counts.items(), key=lambda item: item[0].lower()):
        print(f"{biospecimen}\t{count}")

    count_mismatch = xml_counts != tsv_counts
    totals_mismatch = xml_total != len(tsv_rows) or xml_value_rows != tsv_value_rows
    multiset_mismatch = bool(missing_from_tsv or extra_in_tsv)
    return 1 if (count_mismatch or totals_mismatch or multiset_mismatch) else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--xml",
        type=Path,
        default=DATA_ROOT / "hmdb/hmdb_metabolites.xml",
    )
    parser.add_argument(
        "--tsv",
        type=Path,
        default=Path("src/hmdb_data_parsers/old/hmdb_concentrations.tsv"),
    )
    parser.add_argument("--mismatch-limit", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise SystemExit(audit(args.xml, args.tsv, args.mismatch_limit))


if __name__ == "__main__":
    main()

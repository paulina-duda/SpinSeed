#!/usr/bin/env python3
"""Merge curated CSF metabolite lists into one simulation panel."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSF_LIST = ROOT / "data/metabolites_lists/csf_list.tsv"
DEFAULT_CORE = ROOT / "data/metabolites_lists/csf_panel_core.tsv"
DEFAULT_HIGH = ROOT / "data/metabolites_lists/csf_panel_high_confidence.tsv"
DEFAULT_MEDIUM = ROOT / "data/metabolites_lists/csf_panel_medium_confidence.tsv"
DEFAULT_OPTIONAL = ROOT / "data/metabolites_lists/csf_panel_optional.tsv"
DEFAULT_CONCENTRATIONS = ROOT / "src/hmdb_data_parsers/old/hmdb_concentrations.tsv"
DEFAULT_CSF_DETECTED_SPINBASE = ROOT / "data/spinbase/spinbase_hmdb_csf_detected_1h.json"
DEFAULT_OUTPUT = ROOT / "data/metabolites_lists/csf_simulation_panel.tsv"

CURATED_ID_FIXES = {
    ("HMDB0000132", "glycerol"): ("HMDB0000131", "Glycerol"),
    ("HMDB0000392", "2-hydroxy-3-methylbutyric acid"): ("HMDB0000407", "2-Hydroxy-3-methylbutyric acid"),
    ("HMDB0000407", "3-hydroxyisovaleric acid"): ("HMDB0000754", "3-Hydroxyisovaleric acid"),
}


def _clean(value) -> str:
    return str(value or "").strip()


def _safe_float(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:
        return None
    return out


def _read_tsv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _correct_panel_id_name(hmdb_id: str, name: str) -> tuple[str, str]:
    hmdb_id = _clean(hmdb_id).upper()
    name = _clean(name)
    return CURATED_ID_FIXES.get((hmdb_id, name.lower()), (hmdb_id, name))


def _load_csf_detected_spinbase(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return {
        _clean(item.get("hmdb_id")).upper(): item
        for item in data.get("metabolites", [])
        if _clean(item.get("hmdb_id"))
    }


def _row_min_max_uM(row: dict) -> tuple[float | None, float | None]:
    """Read concentration bounds from either HMDB parser TSV format."""
    min_value = _safe_float(row.get("min_in_uM"))
    max_value = _safe_float(row.get("max_in_uM"))
    if min_value is None or max_value is None:
        min_value = _safe_float(row.get("concentration_min_µM"))
        max_value = _safe_float(row.get("concentration_max_µM"))
    if min_value is None or max_value is None:
        range_text = _clean(row.get("concentration_range[uM]"))
        match = re.search(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*-\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", range_text)
        if match:
            min_value = _safe_float(match.group(1))
            max_value = _safe_float(match.group(2))
    if min_value is None or max_value is None:
        return None, None
    lo, hi = sorted((min_value, max_value))
    # HMDB rows derived from mean +/- SD can go slightly negative; concentrations cannot.
    lo = max(0.0, lo)
    hi = max(0.0, hi)
    if hi <= 0:
        return None, None
    return lo, hi


def _is_csf_biospecimen(value: str) -> bool:
    text = value.strip().lower()
    return "cerebrospinal" in text or "csf" in text


def load_hmdb_csf_concentrations(path: Path) -> dict[str, tuple[float, float, int]]:
    """Collapse CSF HMDB concentration records into one min/max range per HMDB ID."""
    concentrations: dict[str, dict[str, float | int]] = {}
    for row in _read_tsv(path):
        if not _is_csf_biospecimen(_clean(row.get("biospecimen"))):
            continue
        hmdb_id = _clean(row.get("hmdb_id")).upper()
        if not hmdb_id:
            continue
        lo, hi = _row_min_max_uM(row)
        if lo is None or hi is None:
            continue
        entry = concentrations.setdefault(hmdb_id, {"min": lo, "max": hi, "records": 0})
        entry["min"] = min(float(entry["min"]), lo)
        entry["max"] = max(float(entry["max"]), hi)
        entry["records"] = int(entry["records"]) + 1
    return {
        hmdb_id: (float(entry["min"]), float(entry["max"]), int(entry["records"]))
        for hmdb_id, entry in concentrations.items()
    }


def _noise_concentration_range(
    hmdb_id: str,
    hmdb_csf_concentrations: dict[str, tuple[float, float, int]],
    scale: float,
    max_uM: float,
) -> tuple[float, float, str]:
    hmdb_range = hmdb_csf_concentrations.get(hmdb_id)
    if not hmdb_range:
        return 0.0, float(max_uM), "missing_hmdb_csf_concentration_noise_fallback"
    source_min, source_max, record_count = hmdb_range
    lo = min(max(float(source_min) * float(scale), 0.0), float(max_uM))
    hi = min(max(float(source_max) * float(scale), 0.0), float(max_uM))
    if hi <= 0:
        hi = float(max_uM)
    if lo > hi:
        lo = hi
    value_source = (
        f"hmdb_csf_concentration_tsv_scaled_noise_{float(scale):.6g}"
        f"_capped_{float(max_uM):.6g}uM:{record_count}_record"
    )
    if record_count != 1:
        value_source += "s"
    return lo, hi, value_source


def _upsert(
    panel: dict[str, dict],
    hmdb_id: str,
    name: str,
    source: str,
    presence_prob: float,
    min_value: float | None,
    max_value: float | None,
    value_source: str,
    anchor: str = "",
    shift_ppm: str = "",
) -> None:
    hmdb_id = hmdb_id.strip().upper()
    if not hmdb_id or hmdb_id == "TSP-D4":
        return
    entry = panel.setdefault(
        hmdb_id,
        {
            "hmdb_id": hmdb_id,
            "name": name,
            "min_μM": "",
            "max_μM": "",
            "presence_prob": presence_prob,
            "panel": source,
            "panel_sources": source,
            "value_source": value_source,
            "anchor": anchor,
            "shift_ppm": shift_ppm,
        },
    )
    if not entry.get("name") and name:
        entry["name"] = name
    sources = [x for x in entry["panel_sources"].split(";") if x]
    if source not in sources:
        sources.append(source)
    entry["panel_sources"] = ";".join(sources)
    priority = {"core": 0, "high": 1, "medium": 2, "optional": 3, "csf_list": 4}
    if priority.get(source, 99) < priority.get(entry["panel"], 99):
        entry["panel"] = source
        entry["presence_prob"] = presence_prob
    if anchor and anchor not in entry.get("anchor", "").split(";"):
        entry["anchor"] = ";".join([x for x in [entry.get("anchor"), anchor] if x])
    if shift_ppm and shift_ppm not in entry.get("shift_ppm", "").split(";"):
        entry["shift_ppm"] = ";".join([x for x in [entry.get("shift_ppm"), shift_ppm] if x])
    if min_value is not None and max_value is not None:
        entry["min_μM"] = f"{min_value:.6g}"
        entry["max_μM"] = f"{max_value:.6g}"
        entry["value_source"] = value_source


def build_panel(args: argparse.Namespace) -> list[dict]:
    hmdb_csf_concentrations = load_hmdb_csf_concentrations(args.concentrations)
    csf_detected_spinbase = _load_csf_detected_spinbase(args.csf_detected_spinbase)
    panel: dict[str, dict] = {}

    for row in _read_tsv(args.csf_list):
        c_min = _safe_float(row.get("min_μM"))
        c_max = _safe_float(row.get("max_μM"))
        hmdb_id, name = _correct_panel_id_name(row.get("hmdb_id"), row.get("name"))
        _upsert(
            panel,
            hmdb_id,
            name,
            "csf_list",
            float(args.csf_list_presence_prob),
            c_min,
            c_max,
            "csf_list_min_max_uM",
            _clean(row.get("anchor")),
            _clean(row.get("shift_ppm")),
        )

    panel_specs = [
        ("core", args.core, args.core_presence_prob),
        ("high", args.high, args.high_presence_prob),
        ("medium", args.medium, args.medium_presence_prob),
        ("optional", args.optional, args.optional_presence_prob),
    ]
    for source, path, default_prob in panel_specs:
        for row in _read_tsv(path):
            prob = _safe_float(row.get("presence_prob"))
            if prob is None:
                prob = float(default_prob)
            c_min = _safe_float(row.get("min_μM"))
            c_max = _safe_float(row.get("max_μM"))
            value_source = "panel_min_max_uM"
            hmdb_id, name = _correct_panel_id_name(row.get("hmdb_id"), row.get("name"))
            _upsert(
                panel,
                hmdb_id,
                name,
                source,
                float(prob),
                c_min,
                c_max,
                value_source,
                _clean(row.get("anchor")),
                _clean(row.get("shift_ppm")),
            )

    for hmdb_id, metabolite in csf_detected_spinbase.items():
        if hmdb_id in panel:
            continue
        c_min, c_max, value_source = _noise_concentration_range(
            hmdb_id,
            hmdb_csf_concentrations,
            scale=float(args.noise_concentration_scale),
            max_uM=float(args.noise_max_uM),
        )
        _upsert(
            panel,
            hmdb_id,
            _clean(metabolite.get("name")),
            "noise",
            float(args.noise_presence_prob),
            c_min,
            c_max,
            value_source,
        )

    for entry in panel.values():
        hmdb_range = hmdb_csf_concentrations.get(entry["hmdb_id"])
        if entry["panel"] == "noise":
            pass
        elif hmdb_range:
            c_min, c_max, record_count = hmdb_range
            entry["min_μM"] = f"{c_min:.6g}"
            entry["max_μM"] = f"{c_max:.6g}"
            entry["value_source"] = f"hmdb_csf_concentration_tsv:{record_count}_record"
            if record_count != 1:
                entry["value_source"] += "s"
        else:
            entry["min_μM"] = "1"
            entry["max_μM"] = "1"
            entry["value_source"] = "missing_hmdb_csf_concentration_fallback_1"
        if entry["panel"] == "core":
            entry["presence_prob"] = float(args.core_presence_prob)
    priority = {"core": 0, "high": 1, "medium": 2, "optional": 3, "csf_list": 4, "noise": 5}
    return sorted(panel.values(), key=lambda item: (priority.get(item["panel"], 99), item["name"].lower(), item["hmdb_id"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csf-list", type=Path, default=DEFAULT_CSF_LIST)
    parser.add_argument("--core", type=Path, default=DEFAULT_CORE)
    parser.add_argument("--high", type=Path, default=DEFAULT_HIGH)
    parser.add_argument("--medium", type=Path, default=DEFAULT_MEDIUM)
    parser.add_argument("--optional", type=Path, default=DEFAULT_OPTIONAL)
    parser.add_argument("--concentrations", type=Path, default=DEFAULT_CONCENTRATIONS)
    parser.add_argument("--csf-detected-spinbase", type=Path, default=DEFAULT_CSF_DETECTED_SPINBASE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--csf-list-presence-prob", type=float, default=1.0)
    parser.add_argument("--core-presence-prob", type=float, default=1.0)
    parser.add_argument("--high-presence-prob", type=float, default=0.3)
    parser.add_argument("--medium-presence-prob", type=float, default=0.1)
    parser.add_argument("--optional-presence-prob", type=float, default=0.01)
    parser.add_argument("--noise-presence-prob", type=float, default=0.005)
    parser.add_argument("--noise-concentration-scale", type=float, default=0.01)
    parser.add_argument("--noise-max-uM", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_panel(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "hmdb_id",
        "name",
        "min_μM",
        "max_μM",
        "presence_prob",
        "panel",
        "panel_sources",
        "value_source",
        "anchor",
        "shift_ppm",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["panel"]] = counts.get(row["panel"], 0) + 1
    print(f"[OK] wrote {len(rows)} metabolites to {args.output}")
    for panel_name in ("core", "high", "medium", "optional", "csf_list", "noise"):
        if panel_name in counts:
            print(f"[INFO] {panel_name}: {counts[panel_name]}")


if __name__ == "__main__":
    main()

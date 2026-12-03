#!/usr/bin/env python3
"""Build a liver simulation panel from HMDB liver tissue annotations."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from hmdb_manifest import DEFAULT_METADATA, read_metabolite_metadata


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIVER_SPINBASE = ROOT / "data/spinbase/spinbase_hmdb_liver_tissue_1h.json"
DEFAULT_GLOBAL_SPINBASE = ROOT / "data/spinbase/spinbase_1h.json"
DEFAULT_OUTPUT = ROOT / "data/metabolites_lists/liver_simulation_panel.tsv"
DEFAULT_MANIFEST_OUTPUT = ROOT / "data/metabolites_lists/liver_hmdb_location_manifest.tsv"


CORE_IDS = {
    "HMDB0000042",  # Acetic acid
    "HMDB0000043",  # Betaine
    "HMDB0000060",  # Acetoacetic acid
    "HMDB0000097",  # Choline
    "HMDB0000122",  # D-Glucose
    "HMDB0000131",  # Glycerol
    "HMDB0000214",  # Ornithine
    "HMDB0000243",  # Pyruvic acid
    "HMDB0000251",  # Taurine
    "HMDB0000254",  # Succinic acid
    "HMDB0000517",  # L-Arginine
    "HMDB0000562",  # Creatinine
    "HMDB0000696",  # L-Methionine
    "HMDB0000904",  # Citrulline
    "HMDB0001311",  # D-Lactic acid
    "HMDB0001401",  # Glucose 6-phosphate
    "HMDB0001565",  # Phosphorylcholine
    "HMDB0001659",  # Acetone
}

HIGH_IDS = {
    "HMDB0000017",  # 4-Pyridoxic acid
    "HMDB0000033",  # Carnosine
    "HMDB0000070",  # Pipecolic acid
    "HMDB0000092",  # Dimethylglycine
    "HMDB0000128",  # Guanidoacetic acid
    "HMDB0000142",  # Formic acid
    "HMDB0000157",  # Hypoxanthine
    "HMDB0000195",  # Inosine
    "HMDB0000202",  # Methylmalonic acid
    "HMDB0000226",  # Orotic acid
    "HMDB0000292",  # Xanthine
    "HMDB0000294",  # Urea
    "HMDB0000574",  # L-Cysteine
    "HMDB0000691",  # Malonic acid
    "HMDB0000925",  # Trimethylamine N-oxide
    "HMDB0001256",  # Spermine
    "HMDB0001257",  # Spermidine
    "HMDB0001414",  # Putrescine
}

CURATED_LIVER_NMR_MARKERS = {
    "HMDB0000161": "L-Alanine",
    "HMDB0000190": "L-Lactic acid",
    "HMDB0000123": "Glycine",
    "HMDB0000148": "L-Glutamic acid",
    "HMDB0000641": "L-Glutamine",
    "HMDB0000064": "Creatine",
    "HMDB0000094": "Citric acid",
    "HMDB0000011": "3-Hydroxybutyric acid",
    "HMDB0000191": "L-Aspartic acid",
    "HMDB0000177": "L-Histidine",
    "HMDB0000159": "L-Phenylalanine",
    "HMDB0000158": "L-Tyrosine",
    "HMDB0000211": "myo-Inositol",
}

LIPID_BILE_PATTERNS = re.compile(
    r"chol|cholic|deoxy|lithocholic|bile|sterol|steroid|estr|pregnenolone|"
    r"sphing|oleic|dodecanoic|octadecanol|prostaglandin|tocopherol|retinoic|"
    r"vitamin d|bilirubin|sm\(",
    re.IGNORECASE,
)
XENOBIOTIC_PATTERNS = re.compile(
    r"caffeine|nicotine|cotinine|theophylline|theobromine|paraxanthine|"
    r"propranolol|verapamil|metoprolol|naproxen|citalopram|ondansetron|"
    r"venlafaxine|lansoprazole|valproic|salicylic|ethanol|methanol|butanol|"
    r"phenol|phthalic|pyridine|naringenin|genistein|perillic|thymol",
    re.IGNORECASE,
)

PANEL_PRIORS = {
    "core": (20.0, 500.0, 1.0),
    "curated": (5.0, 200.0, 1.0),
    "high": (5.0, 150.0, 0.45),
    "medium": (1.0, 80.0, 0.18),
    "lipid_bile": (0.05, 25.0, 0.05),
    "xenobiotic": (0.01, 5.0, 0.01),
    "noise": (0.01, 2.0, 0.005),
}


def _clean(value) -> str:
    return str(value or "").strip()


def _load_liver_spinbase(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _spinbase_by_id(data: dict) -> dict[str, dict]:
    return {
        _clean(item.get("hmdb_id")).upper(): item
        for item in data.get("metabolites", [])
        if _clean(item.get("hmdb_id"))
    }


def _manifest_by_id(data: dict) -> dict[str, dict]:
    return {
        _clean(item.get("hmdb_id")).upper(): item
        for item in data.get("all_location_metabolites", [])
        if _clean(item.get("hmdb_id"))
    }


def _signal_count(metabolite: dict) -> int:
    return int(len(metabolite.get("signals") or []))


def classify_panel(hmdb_id: str, name: str, preferred_solvent: str, signal_count: int) -> str:
    hmdb_id = hmdb_id.upper()
    if hmdb_id in CORE_IDS:
        return "core"
    if hmdb_id in HIGH_IDS:
        return "high"
    if XENOBIOTIC_PATTERNS.search(name):
        return "xenobiotic"
    if LIPID_BILE_PATTERNS.search(name):
        return "lipid_bile"
    if preferred_solvent.lower() == "water" and signal_count <= 8:
        return "medium"
    if preferred_solvent.lower() == "water" and signal_count <= 15:
        return "noise"
    return "noise"


def build_panel(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    data = _load_liver_spinbase(args.liver_spinbase)
    global_spinbase_data = _load_liver_spinbase(args.global_spinbase)
    spinbase = _spinbase_by_id(data)
    global_spinbase = _spinbase_by_id(global_spinbase_data)
    manifest = _manifest_by_id(data)
    metadata = read_metabolite_metadata(args.metadata)

    rows_by_id: dict[str, dict] = {}
    for hmdb_id in sorted(spinbase):
        metabolite = spinbase[hmdb_id]
        meta = manifest.get(hmdb_id, {})
        name = _clean(metabolite.get("name") or meta.get("name") or hmdb_id)
        preferred_solvent = _clean(meta.get("preferred_solvent") or metabolite.get("solubility"))
        signal_count = _signal_count(metabolite)
        panel = classify_panel(hmdb_id, name, preferred_solvent, signal_count)
        c_min, c_max, probability = PANEL_PRIORS[panel]
        rows_by_id[hmdb_id] = {
            "hmdb_id": hmdb_id,
            "name": name,
            "min_μM": f"{c_min:.6g}",
            "max_μM": f"{c_max:.6g}",
            "presence_prob": f"{probability:.6g}",
            "panel": panel,
            "panel_sources": f"hmdb_liver_tissue_location;{panel}",
            "value_source": f"simulation_prior_{panel}_not_quantitative_liver_hmdb_concentration",
            "anchor": "",
            "shift_ppm": "",
            "smiles": _clean(meta.get("smiles")),
            "preferred_solvent": preferred_solvent,
            "spinbase_signal_count": str(signal_count),
        }

    for hmdb_id, expected_name in CURATED_LIVER_NMR_MARKERS.items():
        hmdb_id = hmdb_id.upper()
        metabolite = global_spinbase.get(hmdb_id)
        if metabolite is None:
            continue
        meta = metadata.get(hmdb_id, {})
        name = _clean(metabolite.get("name") or meta.get("name") or expected_name)
        preferred_solvent = _clean(meta.get("preferred_solvent") or metabolite.get("solubility"))
        signal_count = _signal_count(metabolite)
        if hmdb_id in rows_by_id:
            row = rows_by_id[hmdb_id]
            sources = [x for x in row["panel_sources"].split(";") if x]
            for source in ("curated_liver_nmr_marker", "requested_liver_panel"):
                if source not in sources:
                    sources.append(source)
            row["panel_sources"] = ";".join(sources)
            continue
        c_min, c_max, probability = PANEL_PRIORS["curated"]
        rows_by_id[hmdb_id] = {
            "hmdb_id": hmdb_id,
            "name": name,
            "min_μM": f"{c_min:.6g}",
            "max_μM": f"{c_max:.6g}",
            "presence_prob": f"{probability:.6g}",
            "panel": "curated",
            "panel_sources": "curated_liver_nmr_marker;requested_liver_panel;global_spinbase_1h",
            "value_source": "simulation_prior_curated_not_quantitative_liver_hmdb_concentration",
            "anchor": "",
            "shift_ppm": "",
            "smiles": _clean(meta.get("smiles")),
            "preferred_solvent": preferred_solvent,
            "spinbase_signal_count": str(signal_count),
        }

    rows = list(rows_by_id.values())
    priority = {"core": 0, "curated": 1, "high": 2, "medium": 3, "lipid_bile": 4, "xenobiotic": 5, "noise": 6}
    rows.sort(key=lambda row: (priority.get(row["panel"], 99), row["name"].lower(), row["hmdb_id"]))

    manifest_rows: list[dict] = []
    for hmdb_id in sorted(manifest):
        meta = manifest[hmdb_id]
        has_spinbase = bool(meta.get("has_1h_spinbase"))
        manifest_rows.append(
            {
                "hmdb_id": hmdb_id,
                "name": _clean(meta.get("name")),
                "smiles": _clean(meta.get("smiles")),
                "preferred_solvent": _clean(meta.get("preferred_solvent")),
                "has_1h_spinbase": str(has_spinbase).lower(),
                "spinbase_signal_count": str(int(meta.get("spinbase_signal_count") or 0)),
                "simulation_status": "included_in_liver_simulation_panel" if has_spinbase else "no_1h_spinbase_peaklist",
            }
        )
    return rows, manifest_rows


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--liver-spinbase", type=Path, default=DEFAULT_LIVER_SPINBASE)
    parser.add_argument("--global-spinbase", type=Path, default=DEFAULT_GLOBAL_SPINBASE)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest-output", type=Path, default=DEFAULT_MANIFEST_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, manifest_rows = build_panel(args)
    panel_fields = [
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
        "smiles",
        "preferred_solvent",
        "spinbase_signal_count",
    ]
    manifest_fields = [
        "hmdb_id",
        "name",
        "smiles",
        "preferred_solvent",
        "has_1h_spinbase",
        "spinbase_signal_count",
        "simulation_status",
    ]
    write_tsv(args.output, rows, panel_fields)
    write_tsv(args.manifest_output, manifest_rows, manifest_fields)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["panel"]] = counts.get(row["panel"], 0) + 1
    print(f"[OK] wrote {len(rows)} liver simulation metabolites to {args.output}")
    for panel_name in ("core", "curated", "high", "medium", "lipid_bile", "xenobiotic", "noise"):
        if panel_name in counts:
            print(f"[INFO] {panel_name}: {counts[panel_name]}")
    print(f"[OK] wrote {len(manifest_rows)} HMDB liver annotation rows to {args.manifest_output}")


if __name__ == "__main__":
    main()

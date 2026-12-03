#!/usr/bin/env python3
"""Build and save the CSF-G1 spectral library r1 (src/csf_g1/library.py).

Inputs: the GISSMO systems parsed in isolation (scripts/csf_g1_parse_gissmo.py), the
realism summary of spinsense-ml, the legacy SpinBase and metabolite lists. Every
metabolite a G1 mixture may contain gets an entry: the panel, glucose and TSP as built
from physics, all others (profile table and the four panels) as unresolved legacy lines.
The output is refused if it exists, unless --overwrite.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import evidence, library, spin  # noqa: E402
from spinforge_paths import DATA_ROOT  # noqa: E402
from spinforge_provenance import code_provenance, environment_versions  # noqa: E402

OUT = DATA_ROOT / "derived/csf_g1_r1/library"
PROFILE_INPUT = DATA_ROOT / "experimental/anchors_csf_presat_all23_height.csv"
F_MHZ = 500.23995


def profile_columns() -> list[str]:
    header = PROFILE_INPUT.read_text().splitlines()[0].split(",")
    import pandas as pd
    lists = pd.read_csv(library.CSF_LIST, sep="\t")
    import re

    def norm(text):
        return re.sub(r"[^a-z0-9]+", "", text.strip().lower())

    names = {}
    for _, r in lists.iterrows():   # the copula generator's own name map (_load_name_map)
        name, hmdb = str(r["name"]).strip(), str(r["hmdb_id"]).strip().upper()
        names[norm(name)] = hmdb
        names.setdefault(norm(re.sub(r"\s*\([^)]*\)\s*", "", name)), hmdb)
    out = []
    for col in header[1:]:
        ppm, name = col.split("|", 1)
        if "TSP" in name:
            continue
        hmdb = names.get(norm(name))
        if hmdb is None:
            raise KeyError(f"no HMDB id for profile column {col}")
        out.append(hmdb)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    target = args.out / f"{library.LIBRARY_ID}.json"
    if target.exists() and not args.overwrite:
        raise SystemExit(f"{target} exists; use --overwrite deliberately")
    systems_path = args.out / "gissmo_systems.json"
    systems = json.loads(systems_path.read_text())
    lib = library.build(systems, F_MHZ)
    panel_ids = sorted({str(r["hmdb_id"]).strip().upper() for rows in library.panel_rows().values() for r in rows
                        if str(r["hmdb_id"]).strip().upper().startswith("HMDB")})
    universe = sorted(set(profile_columns()) | set(panel_ids))
    library.add_legacy_entries(lib, universe)
    ab = spin.check_ab_against_hamiltonian(lib["constants"]["citrate_nu0"], lib["constants"]["citrate_d_hz"],
                                           lib["entries"]["HMDB0000094"]["ab"]["j_hz"], F_MHZ)
    targets = {}
    for key in library.TARGET_KEYS:
        hmdb, idx = key.split("__sig")
        sig = [s for s in lib["entries"][hmdb]["signals"] if s["signal_index"] == int(idx)]
        if len(sig) != 1:
            raise ValueError(f"target {key} has no unique signal")
        targets[key] = {"label": sig[0]["label"], "status": sig[0]["status"], "pattern": sig[0]["pattern"]}
    lib["checks"] = {"ab_vs_hamiltonian": ab, "targets": targets, "n_entries": len(lib["entries"]),
                     "status_counts": {s: sum(e["status"] == s for e in lib["entries"].values())
                                       for s in ("validated", "assumed", "unresolved")}}
    lib["provenance"] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {"gissmo_systems": {"path": str(systems_path), "sha256": library.sha256_file(systems_path),
                                      "xml_sha256": {k: v["sha256"] for k, v in systems.items()},
                                      "urls": library.GISSMO_URLS},
                   "realism": {"path": str(evidence.REALISM), "sha256": evidence.sha256(evidence.REALISM)},
                   "legacy_spinbase": {"path": str(library.LEGACY_SPINBASE), "sha256": library.sha256_file(library.LEGACY_SPINBASE)},
                   "legacy_spinbase_general": {"path": str(library.LEGACY_SPINBASE_GENERAL),
                                               "sha256": library.sha256_file(library.LEGACY_SPINBASE_GENERAL)},
                   "csf_list": {"path": str(library.CSF_LIST), "sha256": library.sha256_file(library.CSF_LIST)},
                   "manual_positions": {str(p): library.sha256_file(p) for p in library.MANUAL_POSITIONS},
                   "panels": {k: {"path": str(p), "sha256": library.sha256_file(p)} for k, p in library.PANELS.items()},
                   "profile_input": {"path": str(PROFILE_INPUT), "sha256": library.sha256_file(PROFILE_INPUT)}},
        "code": code_provenance(ROOT), "environment": environment_versions(),
    }
    payload = library.canonical_json({k: v for k, v in lib.items() if k != "provenance"})
    lib["content_sha256"] = library.sha256_bytes(payload)
    args.out.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    partial.write_text(json.dumps(lib, indent=1, default=float) + "\n")
    partial.replace(target)
    print(json.dumps({"written": str(target), "content_sha256": lib["content_sha256"], **lib["checks"]}, indent=1)[:2500])
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Draw the new CSF-G1 parent profiles and check their genealogy.

Mechanism: src/csf_g1/profiles.py (the all23 copula, byte-identical to the original
script at its defaults), presence forced to one for the ten panel metabolites. One table
per role and one for the trial, each with its own seed and id namespace. Checks: no
profile_id and no composition hash shared with csf_c1-c3 (their parents are rows of the
all23 table, all 100 000 of which are hashed), no repeated hash across the new tables.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import library, profiles  # noqa: E402
from spinforge_paths import DATA_ROOT  # noqa: E402
from spinforge_provenance import code_provenance, environment_versions, file_digest  # noqa: E402

INPUT = DATA_ROOT / "experimental/anchors_csf_presat_all23_height.csv"
CSF_LIST = ROOT / "data/metabolites_lists/csf_list.tsv"
SPINBASE = ROOT / "data/spinbase/spinbase_csf_1h.json"
ALL23 = DATA_ROOT / "synthetic/s23/synthetic_all23_csf_presat_height.tsv"
OLD_PROVENANCE = [DATA_ROOT / "synthetic/s23/csf_c1_20000_seed20260916.provenance.tsv",
                  DATA_ROOT / "outputs/csf_c2_12500_seed42/csf_c2_12500_seed42.provenance.tsv",
                  DATA_ROOT / "outputs/csf_c3_12500_seed42/csf_c3_12500_seed42.provenance.tsv"]
TABLES = {"trial": (100, 2026102100), "train": (10000, 2026102101), "dev_select": (1200, 2026102102),
          "dev_cal": (1200, 2026102103), "test": (2000, 2026102104)}
OUT = DATA_ROOT / "derived/csf_g1_r1/profiles"


def row_hashes(frame: pd.DataFrame) -> list[str]:
    cols = [c for c in frame.columns if c != "sample_id"]
    hmdb = [c.split("|")[0] for c in cols]
    return [profiles.composition_hash(dict(zip(hmdb, values))) for values in frame[cols].to_numpy(dtype=float)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prep = profiles.prepare(INPUT, CSF_LIST, SPINBASE, forced_presence_hmdb=set(library.PANEL_METABOLITES))
    if sorted(prep["forced_presence"]) != sorted(library.PANEL_METABOLITES):
        raise RuntimeError(f"forced presence did not reach all panel columns: {prep['forced_presence']}")
    old_ids = set()
    for path in OLD_PROVENANCE:
        old_ids |= set(pd.read_csv(path, sep="\t", usecols=["profile_id"])["profile_id"].astype(str))
    all23 = pd.read_csv(ALL23, sep="\t")
    old_hashes = set(row_hashes(all23))
    new_hashes: dict[str, str] = {}
    report = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "mechanism": "NMR-CSF generate_csf_controls_copula.py (defaults), via src/csf_g1/profiles.py",
              "generator": file_digest(profiles.GENERATOR), "input": file_digest(INPUT),
              "csf_list": file_digest(CSF_LIST), "spinbase_for_column_check": file_digest(SPINBASE),
              "params": prep["params"], "forced_presence_hmdb": prep["forced_presence"],
              "columns": prep["headers"], "old_profile_ids": len(old_ids), "all23_rows_hashed": len(old_hashes),
              "all23": file_digest(ALL23), "old_provenance": [file_digest(p) for p in OLD_PROVENANCE],
              "tables": {}, "code": code_provenance(ROOT), "environment": environment_versions()}
    for role, (num, seed) in TABLES.items():
        target = args.out / f"profiles_{role}.tsv"
        if target.exists() and not args.overwrite:
            raise SystemExit(f"{target} exists; use --overwrite deliberately")
        ids = [f"g1r1-{role}-p{i:06d}" for i in range(num)]
        frame = profiles.to_frame(prep, profiles.draw(prep, num, seed), ids)
        hashes = row_hashes(frame)
        shared_old_id = sorted(set(ids) & old_ids)
        shared_old_hash = sum(h in old_hashes for h in hashes)
        repeated = [h for h in hashes if h in new_hashes]
        for i, h in zip(ids, hashes):
            new_hashes[h] = i
        frame.insert(1, "composition_sha256", hashes)
        partial = target.with_name(target.name + ".partial")
        frame.to_csv(partial, sep="\t", index=False)
        partial.replace(target)
        zeros = {c.split("|")[0]: float((frame[c] == 0).mean()) for c in prep["headers"]}
        report["tables"][role] = {"rows": num, "seed": seed, "file": file_digest(target),
                                  "shared_profile_ids_with_csf_c1_c3": len(shared_old_id),
                                  "shared_composition_hashes_with_all23": int(shared_old_hash),
                                  "repeated_hashes_within_new": len(repeated),
                                  "panel_zero_share": {h: zeros[h] for h in library.PANEL_METABOLITES},
                                  "nonpanel_zero_share": {h: z for h, z in zeros.items() if h not in library.PANEL_METABOLITES}}
        print(role, num, seed, "shared ids", len(shared_old_id), "shared hashes", shared_old_hash, "repeats", len(repeated))
    (args.out / "profiles_manifest.json").write_text(json.dumps(report, indent=1) + "\n")
    bad = [r for r, t in report["tables"].items() if t["shared_profile_ids_with_csf_c1_c3"] or
           t["shared_composition_hashes_with_all23"] or t["repeated_hashes_within_new"]]
    if bad:
        raise SystemExit(f"genealogy check failed for {bad}")
    print("genealogy checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

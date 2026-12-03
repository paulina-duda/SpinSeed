#!/usr/bin/env python3
"""Checks of a CSF-G1 production over every record (docs/csf_g1_kryteria.md, section Produkcja).

Per role: record count, equal background shares (difference at most one), B8 counts by
background source and row class, states, composition hashes unique within the role, across
roles and against the trial; T-8 noise statistics (ACF at 2 mppm and the 0.04-0.06 band per
region) of every record against the experimental range of its series. T-1...T-11 on a sample
run separately with scripts/csf_g1_qc.py --sample. Opening the test file is logged.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from csf_g1 import evidence  # noqa: E402
from csf_g1_qc import REGIONS, experimental_ranges, region_stats  # noqa: E402
from spinforge_paths import DATA_ROOT  # noqa: E402

ROLES = ("train", "dev_select", "dev_cal", "test")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", default="csf_g1_r2")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    base = DATA_ROOT / "outputs" / args.recipe
    out = args.out or DATA_ROOT / "derived" / args.recipe / "production_qc"
    out.mkdir(parents=True, exist_ok=True)
    access = DATA_ROOT / "derived/csf_g1_r1/access/access_log.tsv"
    rows = evidence.source_rows()
    ranges = experimental_ranges(rows)
    report = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "roles": {}}
    hashes: dict[str, str] = {}
    trial = list(csv.DictReader(open(base / "trial" / f"{args.recipe}_trial.provenance.tsv"), delimiter="\t"))
    for r in trial:
        hashes[r["parent_composition_sha256"]] = "trial"
    clashes = []
    acf_all: dict[str, list] = {}
    psd_all: dict[str, list] = {}
    for role in ROLES:
        h5_path = base / role / f"{args.recipe}_{role}.h5"
        prov = list(csv.DictReader(open(base / role / f"{args.recipe}_{role}.provenance.tsv"), delimiter="\t"))
        manifest = json.loads((base / role / f"{args.recipe}_{role}.h5.metadata.json").read_text())
        shares = Counter(r["water_source"] for r in prov)
        b8_valid = sum(r["b8_valid"] == "True" for r in prov)
        b8_eligible = sum(r["b8_eligible"] == "True" for r in prov)
        by_class = {}
        for r in prov:
            c = by_class.setdefault(r["row_tsp_class"], {"n": 0, "valid": 0, "eligible": 0})
            c["n"] += 1; c["valid"] += r["b8_valid"] == "True"; c["eligible"] += r["b8_eligible"] == "True"
        by_source = {}
        for r in prov:
            c = by_source.setdefault(r["water_source"], {"n": 0, "eligible": 0})
            c["n"] += 1; c["eligible"] += r["b8_eligible"] == "True"
        states = {}
        for key in prov[0]:
            if key.startswith("state_"):
                states[key[6:]] = dict(Counter(r[key] for r in prov))
        for r in prov:
            h = r["parent_composition_sha256"]
            if h in hashes:
                clashes.append((role, r["spectrum_id"], hashes[h]))
            hashes[h] = role
        finals = [r["final_composition_sha256"] for r in prov]
        if role == "test":
            with open(access, "a") as handle:
                handle.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}\tClaude\tscripts/csf_g1_production_qc.py\t"
                             f"{h5_path}\tnoise arrays and metadata of every record\tpre-registered integrity checks (T-8, counts)\n")
        per_series: dict[str, dict] = {}
        with h5py.File(h5_path, "r") as h5:
            for r in prov:
                g = h5[r["group"]]
                x, n = g["ppm"][:], g["noise"][:]
                series = rows[r["row_source"]]["series"]
                for lo, hi in REGIONS.values():
                    st = region_stats(x, n, lo, hi)
                    per_series.setdefault(series, {"acf": [], "psd": []})
                    per_series[series]["acf"].append(st["acf_2mppm"]); per_series[series]["psd"].append(st["psd_band"])
                    acf_all.setdefault(series, []).append(st["acf_2mppm"]); psd_all.setdefault(series, []).append(st["psd_band"])
        t8 = {}
        for series, v in per_series.items():
            a, p = float(np.median(v["acf"])), float(np.median(v["psd"]))
            ok = ranges[series]["acf"][0] <= a <= ranges[series]["acf"][1] and ranges[series]["psd"][0] <= p <= ranges[series]["psd"][1]
            t8[series] = {"n_regions": len(v["acf"]), "acf_median": a, "psd_median": p, "acf_exp_range": ranges[series]["acf"],
                          "psd_exp_range": ranges[series]["psd"], "passed": bool(ok)}
        report["roles"][role] = {
            "records": len(prov), "requested": manifest["requested_count"], "complete": manifest.get("complete"),
            "code": {k: manifest["code"].get(k) for k in ("commit", "dirty", "dirty_sha256")},
            "shares": dict(shares), "shares_max_minus_min": max(shares.values()) - min(shares.values()),
            "b8_valid": b8_valid, "b8_eligible": b8_eligible, "b8_by_row_class": by_class, "b8_by_background": by_source,
            "rop_fit_failed": manifest["counts"]["rop_fit_failed"], "states": states,
            "unique_final_hashes": len(set(finals)) == len(finals), "t8": t8,
        }
        print(role, len(prov), "shares", dict(shares), "B8 valid", b8_valid, "eligible", b8_eligible, "T-8", {k: v["passed"] for k, v in t8.items()}, flush=True)
    report["parent_hash_clashes"] = clashes
    report["t8_all_roles"] = {s: {"n_regions": len(acf_all[s]), "acf_median": float(np.median(acf_all[s])),
                                  "psd_median": float(np.median(psd_all[s])), "acf_exp_range": ranges[s]["acf"],
                                  "psd_exp_range": ranges[s]["psd"]} for s in acf_all}
    (out / "production_qc.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    print("parent hash clashes:", len(clashes))
    return 0


if __name__ == "__main__":
    sys.exit(main())

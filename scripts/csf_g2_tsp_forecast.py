#!/usr/bin/env python3
"""Predicted B8 (TSP reference) refusals of CSF-G2 per role and background source, without labels.

Source: the provenance tables of csf_g1_r2 train, dev_select and dev_cal (record -> background
source, parameter row, row class, B8 result); the G1 test is not opened. In r2 a record's TSP
row was drawn uniformly over the sources of its background series, as it is in G2, so every
(background, row) cell has a measured refusal rate. G2 keeps the backgrounds, the row rule and
the TSP model, and a derivative shares its parent's background, TSP and noise, so the G2 rate
of a background source is the mean of its cells over the rows of its series. Test backgrounds
(CSF_291_13, CSF_B_11) were only in the closed G1 test: no prediction.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import registry  # noqa: E402
from csf_g2 import roles  # noqa: E402
from spinforge_paths import DATA_ROOT  # noqa: E402

R2 = DATA_ROOT / "outputs/csf_g1_r2"


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_g2/tsp_forecast")
    args = parser.parse_args()
    cells = defaultdict(lambda: [0, 0])          # (background, row) -> [n, refused]
    by_class = defaultdict(lambda: [0, 0])
    row_class = {}
    for role in ("train", "dev_select", "dev_cal"):
        with open(R2 / role / f"csf_g1_r2_{role}.provenance.tsv") as handle:
            for r in csv.DictReader(handle, delimiter="\t"):
                c = cells[(r["water_source"], r["row_source"])]
                c[0] += 1
                c[1] += r["b8_eligible"] != "True"
                b = by_class[r["row_tsp_class"]]
                b[0] += 1
                b[1] += r["b8_eligible"] != "True"
                row_class[r["row_source"]] = r["row_tsp_class"]
    reg = registry.by_id()
    series_rows = {s: [k for k, v in reg.items() if v["series"] == s] for s in registry.SERIES}
    per_source = {}
    for src, meta in reg.items():
        rows = series_rows[meta["series"]]
        if not all((src, r) in cells for r in rows):
            per_source[src] = {"role_g2": roles.role_of(src), "series": meta["series"], "predicted": None,
                               "reason": "background only in the closed G1 test"}
            continue
        rates = [cells[(src, r)][1] / cells[(src, r)][0] for r in rows]
        n = sum(cells[(src, r)][0] for r in rows)
        k = sum(cells[(src, r)][1] for r in rows)
        per_source[src] = {"role_g2": roles.role_of(src), "series": meta["series"], "predicted": float(np.mean(rates)),
                           "pooled_r2": k / n, "pooled_r2_ci95": wilson(k, n), "r2_records": n, "r2_refused": k,
                           "cells": {r: {"n": cells[(src, r)][0], "refused": cells[(src, r)][1], "row_class": row_class.get(r)}
                                     for r in rows}}
    per_role = {}
    for role, srcs in roles.ROLE_SOURCES.items():
        preds = [per_source[s]["predicted"] for s in srcs]
        if any(p is None for p in preds):
            per_role[role] = {"predicted_refusal_share": None, "ceiling": None, "sources": list(srcs),
                              "note": "no prediction: test backgrounds have r2 data only in the closed G1 test"}
            continue
        lo = float(np.mean([per_source[s]["pooled_r2_ci95"][0] for s in srcs]))
        hi = float(np.mean([per_source[s]["pooled_r2_ci95"][1] for s in srcs]))
        share = float(np.mean(preds))
        per_role[role] = {"predicted_refusal_share": share, "range_from_source_ci95": [lo, hi], "ceiling": 1 - share,
                          "sources": list(srcs), "by_source": {s: per_source[s]["predicted"] for s in srcs},
                          "note": "equal background shares; parents and derivatives alike"}
    rows_any = {}
    for (bg, row), (n, k) in cells.items():
        a = rows_any.setdefault(row, {"n": 0, "refused": 0, "backgrounds_with_refusals": []})
        a["n"] += n
        a["refused"] += k
        if k:
            a["backgrounds_with_refusals"].append(bg)
    report = {"source": "csf_g1_r2 train, dev_select, dev_cal provenance (b8_eligible); G1 test not opened",
              "unit_finding": "refusals depend on the background source (B_10, B_6) with every row of the TXT series, "
                              "not on the row class: the same rows with other backgrounds have none",
              "per_role": per_role, "per_source": per_source,
              "by_row_class_r2": {c: {"n": n, "refused": k} for c, (n, k) in by_class.items()},
              "by_row_r2": rows_any}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tsp_forecast.json").write_text(json.dumps(report, indent=1) + "\n")
    for role, v in per_role.items():
        print(role, v.get("predicted_refusal_share"), v.get("range_from_source_ci95"), v.get("by_source"))
    print("by row class (r2):", dict(report["by_row_class_r2"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

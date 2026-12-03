#!/usr/bin/env python3
"""Summary of the DeepPicker results of every CSF-G1 role (T-12 and R3 counts).

Per role: records ok and failed (with the messages), peaks, nonzero peaks in the ROI,
free_absurd and unavailable peaks, peaks excluded from D by R3, records with at least one
free_absurd peak, the share of peaks at the round limit, and, per target state, how many
targets have a nonzero peak within 10 mppm of their clean maximum (whether D exists for
negatives too). Reading the test role is logged.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spinforge_paths import DATA_ROOT  # noqa: E402


def text(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", default="csf_g1_r2")
    parser.add_argument("--roles", nargs="+", default=["train", "dev_select", "dev_cal", "test"])
    args = parser.parse_args()
    out = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "roles": {}}
    for role in args.roles:
        gen = DATA_ROOT / f"outputs/{args.recipe}/{role}/{args.recipe}_{role}.h5"
        dp = DATA_ROOT / f"derived/{args.recipe}/dp_{role}/{args.recipe}_{role}_deeppicker_arpls_L0.1.h5"
        if role == "test":
            with open(DATA_ROOT / "derived/csf_g1_r1/access/access_log.tsv", "a") as handle:
                handle.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}\tClaude\tscripts/csf_g1_dp_summary.py\t"
                             f"{dp};{gen}\tDP tables; record metadata (states, endpoints)\tcounts for the report (T-12, R3)\n")
        with h5py.File(dp, "r") as h:
            rec, pk = h["records"], h["peaks"]
            status, groups = text(rec["status"][:]), text(rec["group"][:])
            messages = text(rec["message"][:])
            starts, counts = rec["peak_start"][:], rec["peak_count"][:]
            fa, nz, roi = pk["free_absurd"][:], ~pk["zero_height"][:], pk["in_roi"][:]
            excl, rounds, ppm_model = pk["exclude_from_d_input"][:], pk["rounds"][:], pk["ppm_model"][:]
            manifest = json.loads(h.attrs["manifest"])
        per_record_absurd = np.array([int((fa[s:s + c] == 1).sum()) for s, c in zip(starts, counts)])
        by_state: dict[str, list[int]] = {}
        with h5py.File(gen, "r") as g:
            for i, gname in enumerate(groups):
                if status[i] != "ok":
                    continue
                m = json.loads(g[gname].attrs["metadata"])
                s, c = starts[i], counts[i]
                pm = ppm_model[s:s + c][nz[s:s + c]]
                for key, e in m["endpoints"].items():
                    hm = key.split("__")[0]
                    if e["clean_max"] > 0:
                        pos = e["clean_max_ppm"] - m["reference_shift"]
                    else:
                        u = [x for x in m["metabolites_used"] if x["hmdb_id"] == hm][0]
                        sig = [x for x in u["signals"] if f"{hm}__sig{x['signal_index']}" == key][0]
                        pos = float(np.mean(sig["positions"]))
                    st = m["states"][hm]["state"]
                    acc = by_state.setdefault(st, [0, 0])
                    acc[0] += int(np.any(np.abs(pm - pos) <= 0.01)); acc[1] += 1
        failures = Counter(msg.split(";")[0] for st, msg in zip(status, messages) if st != "ok")
        out["roles"][role] = {
            "records": len(status), "ok": status.count("ok"), "failed": len(status) - status.count("ok"),
            "failure_messages": dict(failures), "failed_records": [g for g, st in zip(groups, status) if st != "ok"],
            "peaks": int(fa.size), "nonzero": int(nz.sum()), "nonzero_in_roi": int((nz & roi).sum()),
            "free_absurd_peaks": int((fa == 1).sum()), "unavailable_nonzero_peaks": int(((fa == -1) & nz).sum()),
            "excluded_from_d_input": int(excl.sum()), "records_with_free_absurd": int((per_record_absurd > 0).sum()),
            "rounds_at_limit_share_nonzero": float(((rounds >= 50) & nz).sum() / max(nz.sum(), 1)),
            "targets_with_peak_within_10mppm_by_state": {k: {"with_peak": v[0], "targets": v[1]} for k, v in by_state.items()},
            "dp_manifest": {k: manifest[k] for k in ("input_sha256", "script_commit", "script_dirty", "binaries_sha256", "records_ok")},
        }
        print(role, {k: out["roles"][role][k] for k in ("records", "ok", "failed", "peaks", "free_absurd_peaks",
                                                        "records_with_free_absurd", "unavailable_nonzero_peaks")}, flush=True)
    target = DATA_ROOT / f"derived/{args.recipe}/dp_summary.json"
    target.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("written", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())

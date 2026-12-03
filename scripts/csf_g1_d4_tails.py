#!/usr/bin/env python3
"""D4 of CSF-G1: how much of the ASLS background of a source is the tails of its lines.

Owner decision D4 (2026-10-20): a limited measurement on three train sources, one per
series: CSF_286_8, CSF_B_12, CSF_B_6. For each, the corrected G1 components are fitted to
the TSP-aligned spectrum in 0.4-4.3 ppm together with an explicit local baseline, and the
established ASLS curve of the spectrum is compared with the ASLS curve of the residual
(spectrum minus the fitted components, baseline left in). The difference estimates the
sensitivity of the background to line tails; it is not ground truth of the background.

Fit: non-negative amounts of one column per signal (per spin system for taurine,
myo-inositol and each glucose anomer; both halves of the citrate AB together), each at
shifts of -4..+4 mppm around the row geometry of the source itself; widths from the same
row (L1/L2/L3 rule of the library); a cubic B-spline baseline with free sign. Variants
for the uncertainty range: the metabolite set, the knot spacing and the Lorentz
increment of unmeasured signals. Reads only the three registered sources.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import background, evidence, library, render  # noqa: E402
from spinforge_paths import DATA_ROOT  # noqa: E402
from spinforge_provenance import code_provenance, environment_versions  # noqa: E402

SOURCES = ("CSF_286_8", "CSF_B_12", "CSF_B_6")
FIT = (0.4, 4.3)
REGIONS = ((0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.2))
SHIFTS_MPPM = np.arange(-4, 5)
AXIS = np.linspace(-0.6, 10.2, 27001)
LIB = DATA_ROOT / "derived/csf_g1_r1/library/csf-g1-library-r1.json"
OUT = DATA_ROOT / "derived/csf_g1_r1/d4"
VARIANTS = {
    "nominal": {"universe": "profile", "knot_ppm": 0.1, "l3_shift_hz": 0.0},
    "panel_glucose": {"universe": "panel+glucose", "knot_ppm": 0.1, "l3_shift_hz": 0.0},
    "wide_set": {"universe": "profile+high", "knot_ppm": 0.1, "l3_shift_hz": 0.0},
    "knots_0.05": {"universe": "profile", "knot_ppm": 0.05, "l3_shift_hz": 0.0},
    "knots_0.2": {"universe": "profile", "knot_ppm": 0.2, "l3_shift_hz": 0.0},
    "l3_plus_0.3Hz": {"universe": "profile", "knot_ppm": 0.1, "l3_shift_hz": 0.3},
    "l3_minus_0.3Hz": {"universe": "profile", "knot_ppm": 0.1, "l3_shift_hz": -0.3},
}


def universe(lib: dict, kind: str) -> list[str]:
    sys.path.insert(0, str(ROOT / "scripts"))
    from csf_g1_build_library import profile_columns
    if kind == "panel+glucose":
        return sorted(set(library.PANEL_METABOLITES) | {"HMDB0000122"})
    ids = set(profile_columns())
    if kind == "profile+high":
        ids |= {str(r["hmdb_id"]).strip().upper() for r in library.panel_rows()["high"]}
    return sorted(i for i in ids if i in lib["entries"])


def columns(lib: dict, ids: list[str], row: dict, x: np.ndarray, l3_shift_hz: float) -> tuple[np.ndarray, list[dict]]:
    pool = lib["pool"]
    params, _ = render.position_params(lib, row)
    ref_inc, _ = evidence.reference_increment(row, pool["delta_class_median_hz"])
    blocks, cols = [], []
    for hmdb in ids:
        entry = lib["entries"][hmdb]
        sigs = render.realize(entry, params, lib)
        if entry["model"] == "spin_system":
            if hmdb == "HMDB0000122":
                groups = [[i for i, s in enumerate(entry["signals"]) if s["anomer"] == a] for a in ("alpha", "beta")]
            else:
                groups = [list(range(len(sigs)))]
        elif entry["model"] == "ab":
            groups = [list(range(len(sigs)))]
        else:
            groups = [[i] for i in range(len(sigs))]
        for g in groups:
            if not any(FIT[0] - 0.05 <= float(np.mean(sigs[i]["positions"])) <= FIT[1] + 0.05 for i in g):
                continue
            for shift in SHIFTS_MPPM:
                col = np.zeros_like(x)
                protons = 0.0
                for i in g:
                    s = sigs[i]
                    w = render.width(row, s["delta_key"], pool, ref_inc, lib["f_mhz"])
                    gamma = w["gamma"] + (l3_shift_hz / (2 * lib["f_mhz"]) if w["level"].startswith("L3") else 0.0)
                    col += render.lines(x, s["positions"] + shift * 1e-3, s["weights"], gamma, w["sigma"])
                    protons += float(np.sum(s["weights"]))
                blocks.append(col)
                cols.append({"hmdb_id": hmdb, "signals": [sigs[i]["signal_index"] for i in g], "shift_mppm": int(shift),
                             "area_per_unit": protons})
    return np.column_stack(blocks), cols


def baseline_basis(x: np.ndarray, knot_ppm: float) -> np.ndarray:
    inner = np.arange(FIT[0], FIT[1] + 1e-9, knot_ppm)
    t = np.concatenate([[inner[0]] * 3, inner, [inner[-1]] * 3])
    return BSpline.design_matrix(np.clip(x, inner[0], inner[-1]), t, 3).toarray()


def fit_variant(spec: dict, lib: dict, ids: list[str], row: dict, ppm: np.ndarray, y: np.ndarray) -> dict:
    m = (ppm >= FIT[0]) & (ppm <= FIT[1])
    x, yy = ppm[m], y[m]
    a_sig, cols = columns(lib, ids, row, x, spec["l3_shift_hz"])
    b = baseline_basis(x, spec["knot_ppm"])
    scale = float(np.max(np.abs(yy)))
    design = np.hstack([a_sig, b, -b]) / scale
    start = time.perf_counter()
    coef, rnorm = nnls(design, yy / scale, maxiter=50 * design.shape[1])
    seconds = time.perf_counter() - start
    k = a_sig.shape[1]
    comp = a_sig @ coef[:k]
    base = b @ (coef[k:k + b.shape[1]] - coef[k + b.shape[1]:])
    fitted = np.zeros_like(y); fitted[m] = comp
    baseline = np.full_like(y, np.nan); baseline[m] = base
    areas = {}
    for c, val in zip(cols, coef[:k]):
        areas[c["hmdb_id"]] = areas.get(c["hmdb_id"], 0.0) + float(val) * c["area_per_unit"]
    return {"fitted_components": fitted, "fit_baseline": baseline, "areas": areas, "seconds_nnls": round(seconds, 1),
            "n_columns": int(design.shape[1]), "residual_rms_rel": float(rnorm / np.sqrt(m.sum()))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--sources", nargs="+", default=list(SOURCES))
    args = parser.parse_args()
    if not set(args.sources) <= set(SOURCES):
        raise SystemExit("D4 is approved for CSF_286_8, CSF_B_12 and CSF_B_6 only")
    lib = json.loads(LIB.read_text())
    rows = evidence.source_rows()
    ids = {kind: universe(lib, kind) for kind in ("profile", "profile+high", "panel+glucose")}
    result = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "library": str(LIB),
              "library_content_sha256": lib["content_sha256"], "method": background.METHOD, "fit_ppm": FIT,
              "shifts_mppm": SHIFTS_MPPM.tolist(), "variants": VARIANTS, "regions_ppm": REGIONS,
              "universe": ids, "code": code_provenance(ROOT), "environment": environment_versions(), "sources": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for sid in args.sources:
        spec_src = background.read_source(sid)
        row = rows[sid]
        # align on the row's fit_tsp centre, the frame of its measured positions
        ppm = spec_src["ppm_raw"] - row["tsp"]["centre_ppm"]
        y = spec_src["y"]
        native_src, _ = background.curve({"ppm": ppm, "y": y}, AXIS)
        heights = background.signal_heights(ppm, y)
        level_ref = float(np.median(list(heights.values())))
        out = {"files": spec_src["files"], "row_class": row["tsp_class"], "level_heights": heights,
               "level_height_median": level_ref, "variants": {}}
        for name, spec in VARIANTS.items():
            fit = fit_variant(spec, lib, ids[spec["universe"]], row, ppm, y)
            residual = y - fit["fitted_components"]
            native_res, _ = background.curve({"ppm": ppm, "y": residual}, AXIS)
            drop = native_src - native_res
            regions = []
            for lo, hi in REGIONS:
                m = (ppm >= lo) & (ppm <= hi)
                regions.append({"ppm": [lo, hi], "asls_source_median": float(np.median(native_src[m])),
                                "asls_residual_median": float(np.median(native_res[m])),
                                "drop_median": float(np.median(drop[m])), "drop_p95": float(np.percentile(drop[m], 95)),
                                "drop_over_asls_median": float(np.median(drop[m]) / np.median(native_src[m])),
                                "drop_over_level_height": float(np.median(drop[m]) / level_ref),
                                "residual_rms": float(np.sqrt(np.mean((residual[m] - native_res[m]) ** 2)))})
            out["variants"][name] = {"regions": regions, "areas": fit["areas"], "seconds_nnls": fit["seconds_nnls"],
                                     "n_columns": fit["n_columns"], "residual_rms_rel": fit["residual_rms_rel"]}
            arrays[f"{sid}__{name}__asls_residual"] = native_res.astype(np.float32)
            arrays[f"{sid}__{name}__fitted"] = fit["fitted_components"].astype(np.float32)
            print(f"{sid} {name}: nnls {fit['seconds_nnls']} s, columns {fit['n_columns']}, drop/ASLS by region "
                  + " ".join(f"{r['drop_over_asls_median']:+.2f}" for r in regions), flush=True)
        arrays[f"{sid}__ppm"] = ppm; arrays[f"{sid}__y"] = y.astype(np.float32)
        arrays[f"{sid}__asls_source"] = native_src.astype(np.float32)
        result["sources"][sid] = out
    (args.out / "d4.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    np.savez_compressed(args.out / "d4_arrays.npz", **arrays)
    print("written", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

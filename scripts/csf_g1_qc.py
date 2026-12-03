#!/usr/bin/env python3
"""QC of a CSF-G1 role file against the criteria written before the run (docs/csf_g1_kryteria.md).

T-1 areas, T-2 widths, T-3 J/geometry, T-4 phase, T-5 targets, T-6 reconstruction with the
pinned T1 consumer, T-7 genealogy, T-8 noise, T-9 background, T-10 states, T-11 Rop/B8
fields. T-12 (DP) and T-13 (replay) have their own steps. Every record is checked unless
--sample is given. Results go to <out>/qc.json and are printed as a summary.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import evidence, library, render, spin  # noqa: E402
from processing.signal_level import signal_heights, signal_level  # noqa: E402
from processing.water_scaling import rebuild_water  # noqa: E402

T1 = Path("/home/paulina/Documents/spinsense-ml")
REGIONS = {"low": (-0.6, -0.25), "high": (9.4, 10.1)}
ROI = (0.5, 4.2)


def t1_components():
    pinned = json.loads((T1 / "scripts/csf_t2/legacy_hashes.json").read_text())
    path = T1 / "scripts/csf_t1/components.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != pinned["scripts/csf_t1/components.py"]:
        raise RuntimeError("pinned T1 components.py changed")
    spec = importlib.util.spec_from_file_location("t1_components_qc", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def acf(r, lags):
    r = r - r.mean(); v = float(r @ r)
    return np.array([float(r[:len(r) - k] @ r[k:]) / v for k in range(lags + 1)])


def region_stats(x, noise_arr, lo, hi):
    m = (x >= lo) & (x <= hi)
    xx, yy = x[m], noise_arr[m]
    t = (xx - xx.mean()) / (hi - lo)
    r = yy - np.polyval(np.polyfit(t, yy, 3), t)
    grid = np.arange(lo, hi, 0.0004)
    rg = np.interp(grid, xx, r)
    f, psd = welch(rg, nperseg=256, detrend="constant")
    rel = psd / (2 * rg.var())
    band = (f >= .04) & (f <= .06)
    return {"acf_2mppm": float(acf(rg, 5)[5]), "psd_band": float(rel[band].mean()), "sd": float(rg.std())}


def experimental_ranges(rows: dict) -> dict:
    out = {}
    for series in ("2xx", "B100ul", "TXT"):
        vals = {"acf": [], "psd": []}
        for r in rows.values():
            if r["series"] != series:
                continue
            regions = ("high",) if r["r_rule"] == "upper_region" else ("low", "high")
            for reg in regions:
                vals["acf"].append(r["noise_regions"][reg]["acf"][5])
                vals["psd"].append(r["noise_regions"][reg]["psd_band"])
        out[series] = {k: [float(min(v)), float(max(v))] for k, v in vals.items()}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("h5", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=None, help="check this many records chosen by a fixed seed")
    parser.add_argument("--old-hashes", type=Path, default=None, help="profiles_manifest.json of the new tables")
    args = parser.parse_args()
    t1 = t1_components()
    rows = evidence.source_rows()
    ranges = experimental_ranges(rows)
    fails: dict[str, list] = {f"T-{i}": [] for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)}
    stats = {"noise_ratio": [], "acf": {}, "psd": {}, "states": {}, "gain_by_nonpositive": {}, "b8": [],
             "rop_err": [], "rop_err_by_class": {}, "width_levels": {}, "trace_snr": [], "endpoints": {}}
    with h5py.File(args.h5, "r") as h5:
        manifest = json.loads(h5.attrs["dataset_metadata"])
        cfg = manifest["resolved_config"]
        lib = json.loads(Path(cfg["library"]).read_text())
        bgh = h5py.File(cfg["background_library"], "r")
        bg = {json.loads(bgh[k].attrs["metadata"])["source"]: {"ppm": bgh[k]["ppm"][:], "water": bgh[k]["water"][:],
                                                                "metadata": json.loads(bgh[k].attrs["metadata"])} for k in bgh}
        amp_stats = json.loads(bgh.attrs["library_metadata"])["amplitude"]
        groups = sorted(k for k in h5 if k.startswith("spectrum_"))
        if args.sample:
            rng = np.random.default_rng(20261021)
            groups = sorted(rng.choice(groups, size=min(args.sample, len(groups)), replace=False).tolist())
        f_mhz = lib["f_mhz"]
        parent_hashes, final_hashes = [], []
        jl = lib["entries"]["HMDB0000190"]["signals"][0]["j_hz"]
        for g in groups:
            m = json.loads(h5[g].attrs["metadata"])
            sid = m["spectrum_id"]
            x, y, w, n = (h5[g][k][:] for k in ("ppm", "intensity", "water", "noise"))
            row = rows[m["row_source"]]
            # T-1 areas and T-2 widths and T-4 phase per signal
            for u in m["metabolites_used"] + [m["standard_used"]]:
                entry = lib["entries"][u["hmdb_id"]]
                if entry["model"] != "legacy":
                    total = sum(float(np.sum(s["heights"])) for s in u["signals"])
                    expect = sum(s["protons"] for s in entry["signals"]) if entry["model"] != "spin_system" else \
                        sum(float(np.sum(s["weights"])) for s in entry["signals"])
                    if abs(total - expect) > 1e-9 * expect:
                        fails["T-1"].append((sid, u["hmdb_id"], total, expect))
                    for s in u["signals"]:
                        ls = [x_ for x_ in entry["signals"] if x_["signal_index"] == s["signal_index"]][0]
                        if ls["pattern"] in ("first_order", "fixed_offsets", "ab_upper", "ab_lower"):
                            if abs(float(np.sum(s["heights"])) - ls["protons"]) > 1e-9 * ls["protons"]:
                                fails["T-1"].append((sid, u["hmdb_id"], s["signal_index"], "group protons"))
                for s in u["signals"]:
                    if s["sigma"] != row["tsp"]["sigma_ppm"]:
                        fails["T-2"].append((sid, u["hmdb_id"], s["signal_index"], "sigma"))
                    expect_g = row["tsp"]["gamma_ppm"] + s["lorentz_increment_hz"] / (2 * f_mhz)
                    if abs(s["gamma"] - expect_g) > 1e-12 or s["gamma"] < 0:
                        fails["T-2"].append((sid, u["hmdb_id"], s["signal_index"], "gamma"))
                    stats["width_levels"][s["width_level"]] = stats["width_levels"].get(s["width_level"], 0) + 1
                    if any(v != 0 for v in s["subpeak_phase0_deg"]) or s["multiplet_artifact_applied"]:
                        fails["T-4"].append((sid, u["hmdb_id"], "subpeak/multiplet phase"))
            tier = m["phase"]["tier"]
            if tier != "none":
                t = cfg["phase"]["tiers"][tier]
                if not (t["global_phase0_range"][0] <= m["phase"]["global_phase0_deg"] <= t["global_phase0_range"][1]
                        and t["global_phase1_range"][0] <= m["phase"]["global_phase1_deg"] <= t["global_phase1_range"][1]):
                    fails["T-4"].append((sid, "global phase out of tier range"))
            elif m["phase"]["global_phase0_deg"] != 0 or m["phase"]["global_phase1_deg"] != 0:
                fails["T-4"].append((sid, "phase without tier"))
            # T-3 lactate spacing, citrate AB, measured positions
            lact = [u for u in m["metabolites_used"] if u["hmdb_id"] == "HMDB0000190"][0]
            d = np.diff(lact["signals"][0]["positions"]); q = np.diff(lact["signals"][1]["positions"])
            if np.max(np.abs(np.concatenate([d, q]) - jl / f_mhz)) > 1e-9:
                fails["T-3"].append((sid, "lactate spacing"))
            params, _ = render.position_params(lib, row)
            cit = [u for u in m["metabolites_used"] if u["hmdb_id"] == "HMDB0000094"][0]
            p, _, half = spin.ab_quartet(params["citrate_nu0"], params["citrate_d_hz"], lib["entries"]["HMDB0000094"]["ab"]["j_hz"], f_mhz)
            saved = np.concatenate([cit["signals"][0]["positions"], cit["signals"][1]["positions"]])
            if np.max(np.abs(np.sort(saved) - np.sort(p))) > 1e-12:
                fails["T-3"].append((sid, "citrate AB"))
            ac = [u for u in m["metabolites_used"] if u["hmdb_id"] == "HMDB0000042"][0]["signals"][0]["positions"][0]
            if abs(ac - params["acetate"]) > 1e-12:
                fails["T-3"].append((sid, "acetate position"))
            # T-5 targets
            keys = {f"{u['hmdb_id']}__sig{s['signal_index']}" for u in m["metabolites_used"] for s in u["signals"]}
            missing = [k for k in library.TARGET_KEYS if k not in keys]
            if missing:
                fails["T-5"].append((sid, missing))
            # T-6 reconstruction with T1
            t1.validate_full_axis(x, m, manifest)
            sigs, _ = t1.parse_components(m)
            rec = t1.reconstruct(x, sigs, set(), m["reference_shift"])
            err = float(np.abs(y - w - n - rec.observed_total).max() / np.abs(y).max())
            if err > 1e-9:
                fails["T-6"].append((sid, err))
            # T-7 genealogy within the file
            parent_hashes.append(m["parent_composition_sha256"]); final_hashes.append(m["final_composition_sha256"])
            # T-8 noise
            ratio = m["noise"]["realized_sd"] / m["noise"]["sigma_target"]
            stats["noise_ratio"].append(ratio)
            if abs(ratio - 1) > 0.035:
                fails["T-8"].append((sid, "sd ratio", ratio))
            series = row["series"]
            for reg, (lo, hi) in REGIONS.items():
                rs = region_stats(x, n, lo, hi)
                stats["acf"].setdefault(series, []).append(rs["acf_2mppm"])
                stats["psd"].setdefault(series, []).append(rs["psd_band"])
            # T-9 background
            rebuilt = rebuild_water(x, bg[m["water"]["source"]], m["water"])
            if np.max(np.abs(rebuilt - w)) > 1e-9 * np.max(np.abs(w)):
                fails["T-9"].append((sid, "water rebuild"))
            lo_r, hi_r = amp_stats["ratio_range"]
            if not lo_r <= m["water"]["ratio_drawn"] <= hi_r:
                fails["T-9"].append((sid, "ratio outside train range"))
            pre_meta = json.loads(json.dumps(m))
            for u in pre_meta["metabolites_used"]:
                u["concentration"] = u["amount_positive"]
            psigs, _ = t1.parse_components(pre_meta)
            pre = t1.reconstruct(x, psigs, set(), m["reference_shift"]).observed_total
            level = signal_level(signal_heights(x, pre), amp_stats["reference_heights"])
            recorded = m["water"].get("signal_level_unclipped", m["water"]["signal_level"])
            if abs(level - recorded) > 1e-9 * abs(level):
                fails["T-9"].append((sid, "level not from pre-state spectrum", level, recorded))
            if "level_clip" in m["water"]:
                lo_c, hi_c = m["water"]["level_clip"]
                if abs(m["water"]["signal_level"] - float(np.clip(level, lo_c, hi_c))) > 1e-9 * abs(level):
                    fails["T-9"].append((sid, "clipped level", m["water"]["signal_level"], level))
            nonpos = sum(v["state"] != "positive" for v in m["states"].values())
            stats["gain_by_nonpositive"].setdefault(nonpos, []).append(m["water"]["gain_outside"] / m["water"]["ratio_drawn"])
            # T-10 states (and, for the SNR rule, the positive amount of every metabolite)
            sigma_noise = m["noise"]["sigma_target"]
            if m.get("amount_rule") == "snr_loguniform_v1":
                am = cfg["amounts"]
                hi_snr = am["cap_over_rop"] * m["rop_clean"] / sigma_noise
                for u in m["metabolites_used"]:
                    best = 0.0
                    lo, hi = (ROI if u["panel"] else (None, None))
                    for s in u["signals"]:
                        amp = np.asarray(s["heights"]) * s["manual_signal_scale_factor"] * u["amount_positive"]
                        mx, _ = render.clean_maximum(np.asarray(s["positions"]), amp, s["sigma"], s["gamma"], lo=lo, hi=hi)
                        best = max(best, mx)
                    snr = best / sigma_noise
                    stats.setdefault("snr_positive", []).append((u["panel"], snr, best / m["rop_clean"]))
                    if abs(snr / u["snr_positive_target"] - 1) > 1e-9 or not am["snr_min"] * (1 - 1e-12) <= snr <= hi_snr * (1 + 1e-12):
                        fails["T-10"].append((sid, u["hmdb_id"], "positive snr", snr, u["snr_positive_target"]))
            for u in m["metabolites_used"]:
                if not u["panel"]:
                    continue
                st = u["g1_state"]
                stats["states"].setdefault(u["hmdb_id"], {}).setdefault(st, 0)
                stats["states"][u["hmdb_id"]][st] += 1
                if st == "absent" and u["concentration"] != 0:
                    fails["T-10"].append((sid, u["hmdb_id"], "absent with amount"))
                if st == "positive" and u["concentration"] != u["amount_positive"]:
                    fails["T-10"].append((sid, u["hmdb_id"], "positive amount"))
                if st == "trace":
                    best = 0.0
                    for s in u["signals"]:
                        amp = np.asarray(s["heights"]) * s["manual_signal_scale_factor"] * u["concentration"]
                        mx, _ = render.clean_maximum(np.asarray(s["positions"]), amp, s["sigma"], s["gamma"], lo=ROI[0], hi=ROI[1])
                        best = max(best, mx)
                    snr = best / sigma_noise
                    stats["trace_snr"].append(snr)
                    if abs(snr / u["trace_snr_target"] - 1) > 1e-9 or not 0.5 <= snr <= 3.0:
                        fails["T-10"].append((sid, u["hmdb_id"], "trace snr", snr, u["trace_snr_target"]))
            # T-11 Rop/B8
            b8 = m.get("b8")
            if not b8 or not {"valid", "reasons", "eligible", "eligible_reasons", "policy_version"} <= set(b8):
                fails["T-11"].append((sid, "b8 fields"))
            else:
                stats["b8"].append({"id": sid, "row": m["row_source"], "class": m["row_tsp_class"], **b8})
                if "height" in m.get("rop_fit", {}):
                    e = m["rop_fit"]["height"] / m["rop_clean"] - 1
                    stats["rop_err"].append(e)
                    stats["rop_err_by_class"].setdefault(m["row_tsp_class"], []).append(e)
            for k, v in m["endpoints"].items():
                stats["endpoints"].setdefault(k, []).append(v["over_rop_clean"])
        bgh.close()
    if len(set(parent_hashes)) != len(parent_hashes) or len(set(final_hashes)) != len(final_hashes):
        fails["T-7"].append("repeated composition hash within the file")
    if args.old_hashes:
        pm = json.loads(args.old_hashes.read_text())
        for role, t in pm["tables"].items():
            if t["shared_profile_ids_with_csf_c1_c3"] or t["shared_composition_hashes_with_all23"] or t["repeated_hashes_within_new"]:
                fails["T-7"].append(f"profile table {role} failed its genealogy check")
    mean_ratio = float(np.mean(stats["noise_ratio"]))
    if abs(mean_ratio - 1) > 0.005:
        fails["T-8"].append(("mean sd ratio", mean_ratio))
    noise_summary = {}
    for series in stats["acf"]:
        a, p = np.array(stats["acf"][series]), np.array(stats["psd"][series])
        lo_a, hi_a = ranges[series]["acf"]; lo_p, hi_p = ranges[series]["psd"]
        noise_summary[series] = {"acf_median": float(np.median(a)), "acf_exp_range": [lo_a, hi_a],
                                 "psd_median": float(np.median(p)), "psd_exp_range": [lo_p, hi_p], "n_regions": int(a.size)}
        if not (lo_a <= np.median(a) <= hi_a and lo_p <= np.median(p) <= hi_p):
            fails["T-8"].append((series, "median ACF/PSD outside the experimental range"))
    b8 = stats["b8"]
    summary = {
        "file": str(args.h5), "records_checked": len(groups),
        "fails": {k: len(v) for k, v in fails.items()}, "fail_examples": {k: v[:5] for k, v in fails.items() if v},
        "noise": {"sd_ratio_mean": mean_ratio, "sd_ratio_min": float(np.min(stats["noise_ratio"])),
                  "sd_ratio_max": float(np.max(stats["noise_ratio"])), "per_series": noise_summary},
        "states": stats["states"], "trace_snr": [float(np.min(stats["trace_snr"])) if stats["trace_snr"] else None,
                                                 float(np.max(stats["trace_snr"])) if stats["trace_snr"] else None],
        "width_levels": stats["width_levels"],
        "b8": {"valid": sum(r["valid"] for r in b8), "eligible": sum(r["eligible"] for r in b8), "n": len(b8),
               "by_row_class": {c: {"n": sum(r["class"] == c for r in b8), "valid": sum(r["valid"] for r in b8 if r["class"] == c),
                                    "eligible": sum(r["eligible"] for r in b8 if r["class"] == c)}
                                for c in sorted({r["class"] for r in b8})},
               "reasons": sorted({";".join(r["reasons"]) for r in b8})},
        "rop_fit_vs_clean": {"median": float(np.median(stats["rop_err"])), "p5": float(np.percentile(stats["rop_err"], 5)),
                             "p95": float(np.percentile(stats["rop_err"], 95)),
                             "by_class": {c: [float(np.median(v)), float(np.max(np.abs(v)))] for c, v in stats["rop_err_by_class"].items()}},
        "background_level_over_ratio_by_nonpositive_states": {int(k): [float(np.median(v)), len(v)]
                                                              for k, v in sorted(stats["gain_by_nonpositive"].items())},
        "endpoint_over_rop_clean": {k: [float(np.percentile(v, 5)), float(np.median(v)), float(np.percentile(v, 95))]
                                    for k, v in sorted(stats["endpoints"].items())},
        "positive_snr_quartiles": {grp: [float(np.percentile([x[1] for x in stats.get("snr_positive", []) if x[0] == flag], q))
                                         for q in (0, 25, 50, 75, 100)]
                                   for grp, flag in (("targets", True), ("interferents", False))
                                   if any(x[0] == flag for x in stats.get("snr_positive", []))},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "qc.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(json.dumps({k: summary[k] for k in ("records_checked", "fails", "noise", "b8", "rop_fit_vs_clean")}, indent=1, default=float))
    print("fail examples:", json.dumps(summary["fail_examples"], default=str)[:2000])
    return 0 if not any(fails.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

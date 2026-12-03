#!/usr/bin/env python3
"""Shift table of CSF-G2: supports, provenance and resulting deviation shares per parameter and signal.

Per position parameter: [a, b], centre, shape, provenance, number of measurements, dependence.
Per target signal, Monte Carlo of the recipe (positions from the position model; width from a
row drawn uniformly over the sources of each series; phase tier, signal and global phases from
the config): shares of |deviation| in <=0.2, 0.2-1, 1-2, 2-3.5, 3.5-6 and >6 mppm for the centre
(intensity-weighted, against the prior centre) and for the phased maximum (the local maximum of
the phased signal next to its clean maximum, against the clean maximum of the prior lines with
the same width); per series, since positions do not depend on the source and widths only through
its series. Also the creatine-creatinine CH3 gap and the Spearman correlations of measured pairs.
Output: shift_table.json and shift_table_signals.tsv (default derived/csf_g2/shift_table/).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import evidence, library, registry, render  # noqa: E402
from csf_g1.generate import observed_max_analytic  # noqa: E402
from csf_g2 import generate, positions  # noqa: E402
from spinforge_paths import DATA_ROOT, expand_data_paths  # noqa: E402

BINS = [0.0, 0.2, 1.0, 2.0, 3.5, 6.0, np.inf]
LABELS = ["<=0.2", "0.2-1", "1-2", "2-3.5", "3.5-6", ">6"]


def shares(dev_mppm: np.ndarray) -> dict:
    a = np.abs(np.asarray(dev_mppm))
    counts = np.histogram(a, bins=BINS)[0]
    return {lab: float(c / a.size) for lab, c in zip(LABELS, counts)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "src/config_csf_g2_r1.yaml")
    parser.add_argument("--draws", type=int, default=2000, help="per series")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_g2/shift_table")
    args = parser.parse_args()
    cfg = expand_data_paths(yaml.safe_load(args.config.read_text()))
    ctx = generate.Context(cfg)
    lib, model, f = ctx.lib, ctx.model, ctx.f_mhz
    rng = np.random.default_rng(np.random.SeedSequence([20261026, 0x5348494654]))
    x = ctx.axis
    tiers = cfg["phase"]["tiers"]
    per_signal = {k: {"centre": [], "max": {s: [] for s in registry.SERIES}} for k in library.TARGET_KEYS}
    for series in registry.SERIES:
        rows = [ctx.rows[s] for s in ctx.series_sources[series]]
        for _ in range(args.draws):
            params, legacy_t, _meta = model.draw(rng)
            row = rows[int(rng.integers(len(rows)))]
            ref_inc, _ = evidence.reference_increment(row, ctx.pool["delta_class_median_hz"])
            draw = rng.random()
            tier, acc = "none", 0.0
            for name in ("very_mild", "normal", "strong"):
                acc += tiers[name]["spectrum_prob"]
                if draw < acc:
                    tier = name
                    break
            t = tiers.get(tier, {})
            g0 = float(rng.uniform(*t["global_phase0_range"])) if tier != "none" else 0.0
            g1 = float(rng.uniform(*t["global_phase1_range"])) if tier != "none" else 0.0
            for key, (hmdb, idx) in ctx.targets.items():
                entry = lib["entries"][hmdb]
                sig = [s for s in positions.realize(entry, params, lib, legacy_t) if s["signal_index"] == idx][0]
                prior = [s for s in positions.realize(entry, ctx.prior_params, lib, ctx.prior_legacy)
                         if s["signal_index"] == idx][0]
                w = render.width(row, sig["delta_key"], ctx.pool, ref_inc, f)
                centre = float(np.average(sig["positions"], weights=sig["weights"]))
                if series == registry.SERIES[0]:
                    per_signal[key]["centre"].append(1e3 * (centre - ctx.prior_centre[key]))
                ph = (tier != "none" and rng.random() < t["signal_phase_chance"])
                p0 = float(rng.uniform(*t["signal_phase0_range"])) if ph else 0.0
                p1 = float(rng.uniform(*t["signal_phase1_range"])) if ph else 0.0
                _, cm = render.clean_maximum(sig["positions"], sig["weights"], w["sigma"], w["gamma"])
                _, cm0 = render.clean_maximum(prior["positions"], prior["weights"], w["sigma"], w["gamma"])
                _, pm = observed_max_analytic(sig["positions"], sig["weights"], w["sigma"], w["gamma"], p0, p1, ph, g0, g1,
                                              float(cfg["phase"]["pivot_ppm"]), float(cfg["phase"]["pivot_ppm"]), x, cm)
                per_signal[key]["max"][series].append(1e3 * (pm - cm0))
        print(series, "done", flush=True)
    sig_rows, out_signals = [], {}
    for key, v in per_signal.items():
        hmdb, idx = ctx.targets[key]
        entry = lib["entries"][hmdb]
        s = [s for s in entry["signals"] if s["signal_index"] == idx][0]
        param = s.get("position_param") or "citrate_nu0+citrate_d_hz"
        prov = ("measured" if param in model.marginals or param.startswith("citrate") else
                f"follows {positions.FOLLOW[param]}" if param in positions.FOLLOW else "assumed")
        c = np.asarray(v["centre"])
        allmax = np.concatenate([np.asarray(m) for m in v["max"].values()])
        out_signals[key] = {
            "name": entry["name"], "label": s.get("label"), "param": param, "provenance": prov,
            "prior_centre_ppm": ctx.prior_centre[key], "centre_support_ppm": ctx.centre_support[key],
            "centre_quantiles_mppm": {q: float(np.quantile(c, q)) for q in (0.01, 0.05, 0.5, 0.95, 0.99)},
            "centre_shares": shares(c), "max_shares_all": shares(allmax),
            "max_shares_by_series": {se: shares(m) for se, m in v["max"].items()},
            "distinct_centres": int(np.unique(c).size), "draws": int(c.size)}
        sig_rows.append([key, entry["name"], s.get("label"), param, prov, f"{ctx.prior_centre[key]:.5f}",
                         f"{ctx.centre_support[key][0]:.5f}", f"{ctx.centre_support[key][1]:.5f}"]
                        + [f"{out_signals[key]['centre_shares'][lab]:.3f}" for lab in LABELS]
                        + [f"{out_signals[key]['max_shares_all'][lab]:.3f}" for lab in LABELS])
    # pairs and the creatine-creatinine gap, from the model and from the measurements
    q = model.copula.sample(40000, np.random.default_rng(7))
    vals = {p: model.marginals[p].ppf(q[p]) for p in q}
    gap = 1e3 * (vals["creatinine_ch3"] - vals["creatine_ch3"])
    meas_gap = [1e3 * (model.values["creatinine_ch3"][s] - model.values["creatine_ch3"][s]) for s in model.values["creatine_ch3"]]
    pairs = {}
    names = list(vals)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = sorted(set(model.values[a]) & set(model.values[b]))
            pairs[f"{a}|{b}"] = {"measured": float(stats.spearmanr([model.values[a][s] for s in common],
                                                                   [model.values[b][s] for s in common]).statistic),
                                 "n": len(common), "model": float(stats.spearmanr(vals[a], vals[b]).statistic)}
    table = {"parameters": model.describe(), "signals": out_signals,
             "cr_crn_ch3_gap_mppm": {"measured": sorted(meas_gap),
                                     "model_quantiles": {q_: float(np.quantile(gap, q_)) for q_ in (0.001, 0.01, 0.5, 0.99, 0.999)},
                                     "model_min_max": [float(gap.min()), float(gap.max())],
                                     "order_swap_share": float(np.mean(gap <= 0))},
             "rank_correlations": pairs, "bins_mppm": LABELS, "draws_per_series": args.draws}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "shift_table.json").write_text(json.dumps(table, indent=1, default=float) + "\n")
    with open(args.out / "shift_table_signals.tsv", "w") as handle:
        handle.write("\t".join(["target_key", "name", "label", "param", "provenance", "prior_centre_ppm", "centre_support_lo",
                                "centre_support_hi"] + [f"centre_{lab}" for lab in LABELS] + [f"max_{lab}" for lab in LABELS]) + "\n")
        for r in sig_rows:
            handle.write("\t".join(str(v) for v in r) + "\n")
    print(json.dumps(table["cr_crn_ch3_gap_mppm"]["model_quantiles"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

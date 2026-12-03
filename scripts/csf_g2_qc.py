#!/usr/bin/env python3
"""Checks of a CSF-G2 role file (trial or production), fixed before the trial was looked at.

Q1 reconstruction: T1 (spinsense-ml scripts/csf_t1/components.py) rebuilds intensity - water -
   noise from metabolites_used + decoys_used + standard_used on a sample of every record kind
   and type; background rebuilt from its metadata.
Q2 positions: per measured parameter, distinct values among parents, none outside the support
   or within 1e-12 ppm of an edge, KS against the decided marginal; the same for the assumed
   translations; Spearman rank correlations and the creatine-creatinine CH3 gap.
Q3 derivatives: water and noise arrays identical to the parent; every component the change does
   not touch keeps its amount and per-signal factors (proportions within molecules intact);
   removal sets the whole metabolite to zero; amounts x0.5/x2 scale it whole.
Q4 banks: counts by type and source and by type and focal signal; interventions per signal and
   source; cal split per source.
Q5 decoys against targets (two-sample KS): centre deviation from the prior in units of the
   centre support half-width, log SNR, signal phase; width factor inside [0.8, 1.2].
Q6 citrate: lines equal the AB quartet from the record's (nu0, D) with the library J, and the
   analytic AB equals the Hamiltonian.
Q7 interventions: moves, sibling windows, copies, decoys and targets at the prior.
Q8 determinism: a sample of parents regenerated in process gives bit-identical arrays and
   metadata; record versions equal the hashes of the files used.
Q9 states and B8 counts.
A closed (test) role is not opened: only its manifest's completeness and record counts by kind
and type are compared with the plan, and that reading is logged. Its states and B8 results are
not read (whether to count test refusals before evaluation is the owner's decision, R11).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import csf_g2_generate as cli  # noqa: E402
from csf_g1 import library, spin  # noqa: E402
from csf_g2 import banks, generate, positions, unknown  # noqa: E402
from spinforge_h5 import spectrum_group_name  # noqa: E402
from spinforge_provenance import file_digest  # noqa: E402

T1 = Path("/home/paulina/Documents/spinsense-ml/scripts/csf_t1/components.py")


def load_t1():
    spec = importlib.util.spec_from_file_location("t1_components_g2qc", T1)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "src/config_csf_g2_r1.yaml")
    parser.add_argument("--role", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=4, help="records per (kind, type) for Q1")
    parser.add_argument("--replay", type=int, default=6, help="parents regenerated for Q8")
    args = parser.parse_args()
    cfg = cli.load_config(args.config)
    role_cfg = cfg["roles"][args.role]
    closed = bool(role_cfg.get("closed"))
    base = cli.DATA_ROOT / f"outputs/{cfg['dataset_id']}/{args.role}"
    h5_path = base / f"{cfg['recipe_id']}_{args.role}.h5"
    manifest = json.loads((base / f"{cfg['recipe_id']}_{args.role}.h5.metadata.json").read_text())
    if closed:
        cli.log_access(base / f"{cfg['recipe_id']}_{args.role}.h5.metadata.json",
                       "completeness and record counts by kind and type (manifest only)",
                       "integrity of the closed test role (csf_g2_qc.py)")
        lib = json.loads(Path(cfg["library"]).read_text())
        plan = cli.build_plan(cfg, args.role, role_cfg, lib)
        planned = Counter({"parent": plan["n"]})
        planned_types = Counter({"parent": plan["n"]})
        for recs in plan["records"].values():
            for _, spec in recs:
                planned[spec["bank"] if spec["bank"] == "intervention" else "derivative"] += 1
                planned_types[spec["type"]] += 1
        c = manifest["counts"]
        report = {"role": args.role, "closed": True, "complete": manifest.get("complete"),
                  "actual_count": manifest["actual_count"], "requested_records": manifest["requested_records"],
                  "by_kind_matches_plan": c["by_kind"] == dict(planned), "by_type_matches_plan": c["by_type"] == dict(planned_types),
                  "versions": manifest["versions"], "code": {k: manifest["code"].get(k) for k in ("commit", "dirty")}}
        report["passed"] = bool(report["complete"] and report["actual_count"] == report["requested_records"]
                                and report["by_kind_matches_plan"] and report["by_type_matches_plan"])
        return finish(args.out, report)
    prov = list(csv.DictReader(open(base / f"{cfg['recipe_id']}_{args.role}.provenance.tsv"), delimiter="\t"))
    ctx = generate.Context(dict(cfg, _versions=manifest["versions"]))
    lib = ctx.lib
    report: dict = {"role": args.role, "file": str(h5_path), "records": len(prov), "closed": closed}
    rng = np.random.default_rng(20261026)
    meta_by_id: dict[int, dict] = {}

    def meta(h5, sid):
        if sid not in meta_by_id:
            meta_by_id[sid] = json.loads(h5[spectrum_group_name(sid)].attrs["metadata"])
        return meta_by_id[sid]

    with h5py.File(h5_path, "r") as h5:
        parents = [int(r["spectrum_id"]) for r in prov if r["record_kind"] == "parent"]
        # ---- Q1 reconstruction ----------------------------------------------------------------
        t1 = load_t1()
        groups = defaultdict(list)
        for r in prov:
            groups[(r["record_kind"], r["derivation_type"])].append(int(r["spectrum_id"]))
        sample = []
        for key, ids in sorted(groups.items()):
            sample += [ids[int(k)] for k in rng.permutation(len(ids))[:args.sample]]
        worst, worst_water = 0.0, 0.0
        for sid in sample:
            g = h5[spectrum_group_name(sid)]
            m = meta(h5, sid)
            m2 = dict(m, metabolites_used=m["metabolites_used"] + m["decoys_used"])
            x = g["ppm"][:]
            t1.validate_full_axis(x, m2, {"resolved_config": manifest["resolved_config"]})
            signals, _ = t1.parse_components(m2)
            total = t1.reconstruct(x, signals, set(), m2["reference_shift"]).observed_total
            inten = g["intensity"][:]
            worst = max(worst, float(np.abs(inten - g["water"][:] - g["noise"][:] - total).max() / np.abs(inten).max()))
            worst_water = max(worst_water, float(np.abs(generate.rebuild_background(ctx, m, x) - g["water"][:]).max()
                                                 / np.abs(g["water"][:]).max()))
        report["Q1_reconstruction"] = {"records": len(sample), "kinds_types": len(groups),
                                       "max_relative_residual": worst, "max_relative_water_rebuild": worst_water,
                                       "passed": worst < 1e-9 and worst_water < 1e-12}
        # ---- Q2 positions -----------------------------------------------------------------------
        vals = defaultdict(list)
        assumed = defaultdict(list)
        legacy = []
        gaps = []
        for sid in parents:
            m = meta(h5, sid)
            for p, v in m["positions"]["measured"].items():
                vals[p].append(v)
            for hmdb, t in m["positions"]["assumed_translation_ppm"].items():
                assumed[hmdb].append(t)
            legacy += [u["legacy_translation_ppm"] for u in m["metabolites_used"] if u["legacy_translation_ppm"] is not None]
            gaps.append(m["positions"]["params"]["creatinine_ch3"] - m["positions"]["params"]["creatine_ch3"])
        q2 = {}
        for p, v in vals.items():
            mg = ctx.model.marginals[p]
            v = np.asarray(v)
            q2[p] = {"n": int(v.size), "distinct": int(np.unique(v).size), "outside": int(np.sum((v < mg.a) | (v > mg.b))),
                     "at_edge": int(np.sum((np.abs(v - mg.a) < 1e-12) | (np.abs(v - mg.b) < 1e-12))),
                     "ks_p": float(stats.kstest(v, mg.cdf).pvalue)}
        for hmdb, v in assumed.items():
            mg = ctx.model.assumed[hmdb]["marginal"]
            v = np.asarray(v)
            q2[f"assumed:{hmdb}"] = {"n": int(v.size), "distinct": int(np.unique(v).size),
                                     "outside": int(np.sum((v < mg.a) | (v > mg.b))), "ks_p": float(stats.kstest(v, mg.cdf).pvalue)}
        legacy = np.asarray(legacy)
        lm = ctx.model.legacy_marginal
        q2["legacy_translations_present"] = {"n": int(legacy.size), "distinct": int(np.unique(legacy).size),
                                             "outside": int(np.sum((legacy < lm.a) | (legacy > lm.b))),
                                             "ks_p": float(stats.kstest(legacy, lm.cdf).pvalue)}
        names = list(vals)
        rho_model = stats.spearmanr(np.column_stack([vals[p] for p in names])).statistic
        rho_meas = {}
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if j <= i:
                    continue
                common = sorted(set(ctx.model.values[a]) & set(ctx.model.values[b]))
                r = stats.spearmanr([ctx.model.values[a][s] for s in common], [ctx.model.values[b][s] for s in common]).statistic
                rho_meas[f"{a}|{b}"] = {"measured": float(r), "n": len(common), "records": float(rho_model[i, j])}
        meas_gap = [ctx.model.values["creatinine_ch3"][s] - ctx.model.values["creatine_ch3"][s]
                    for s in ctx.model.values["creatine_ch3"]]
        report["Q2_positions"] = {
            "parameters": q2, "rank_correlations": rho_meas,
            "cr_crn_gap_mppm": {"measured_min_max": [1e3 * min(meas_gap), 1e3 * max(meas_gap)],
                                "records_q01_q50_q99": [float(1e3 * np.quantile(gaps, q)) for q in (0.01, 0.5, 0.99)],
                                "records_min_max": [1e3 * min(gaps), 1e3 * max(gaps)], "order_swaps": int(np.sum(np.asarray(gaps) <= 0))},
            "passed": all(v["distinct"] == v["n"] and v["outside"] == 0 and v.get("at_edge", 0) == 0
                          for v in q2.values() if "distinct" in v)}
        # ---- Q3 derivatives ------------------------------------------------------------------------
        bad, checked = [], 0
        for r in prov:
            if r["record_kind"] == "parent":
                continue
            sid, pid = int(r["spectrum_id"]), int(r["parent_spectrum_id"])
            if rng.random() > max(0.25, 400 / max(1, len(prov))):
                continue
            checked += 1
            g, gp = h5[spectrum_group_name(sid)], h5[spectrum_group_name(pid)]
            if not (np.array_equal(g["water"][:], gp["water"][:]) and np.array_equal(g["noise"][:], gp["noise"][:])):
                bad.append((sid, "water/noise"))
            m, mp = meta(h5, sid), meta(h5, pid)
            d = m["derivation"]
            focal = d["focal_hmdb"]
            pu = {u["hmdb_id"]: u for u in mp["metabolites_used"]}
            for u in m["metabolites_used"]:
                up = pu[u["hmdb_id"]]
                f_now = [s["manual_signal_scale_factor"] for s in u["signals"]]
                f_par = [s["manual_signal_scale_factor"] for s in up["signals"]]
                if u["hmdb_id"] != focal:
                    if u["concentration"] != up["concentration"] or f_now != f_par:
                        bad.append((sid, f"untouched {u['hmdb_id']} changed"))
                    continue
                t = d["type"]
                if t in ("remove_metabolite", "unknown_in_place", "copy_in_place", "decoy_at_prior"):
                    if u["concentration"] != 0.0:
                        bad.append((sid, "focal not removed"))
                elif t in ("amount_x0.5", "amount_x2"):
                    f = 0.5 if t == "amount_x0.5" else 2.0
                    if abs(u["concentration"] - f * up["concentration"]) > 1e-12 * up["concentration"] or f_now != f_par:
                        bad.append((sid, "amount factor"))
                elif t.startswith("siblings_"):
                    if u["concentration"] != up["concentration"]:
                        bad.append((sid, "sibling context changed the amount"))
                else:
                    if u["concentration"] != up["concentration"] or f_now != f_par:
                        bad.append((sid, f"{t} changed amounts"))
        report["Q3_derivatives"] = {"checked": checked, "violations": bad[:20], "n_violations": len(bad), "passed": not bad}
        # ---- Q4 banks ----------------------------------------------------------------------------------
        der = [r for r in prov if r["record_kind"] == "derivative"]
        by_type_source = Counter((r["derivation_type"], r["water_source"]) for r in der)
        by_type_key = Counter((r["derivation_type"], r["focal_target_key"]) for r in der)
        inter = [r for r in prov if r["record_kind"] == "intervention"]
        inter_parents = Counter((r["focal_target_key"], r["water_source"]) for r in inter if r["derivation_type"] == "amount_x2")
        cal = Counter((r["water_source"], r["cal_split"]) for r in prov if r["record_kind"] == "parent" and r["cal_split"])
        types = sorted({t for t, _ in by_type_source})
        report["Q4_banks"] = {
            "derivatives": len(der), "parents": len(parents),
            "per_type_per_source_min_max": {t: [min(c for (tt, s), c in by_type_source.items() if tt == t),
                                                max(c for (tt, s), c in by_type_source.items() if tt == t)] for t in types},
            "per_type_per_signal_min_max": {t: [min(c for (tt, k), c in by_type_key.items() if tt == t),
                                                max(c for (tt, k), c in by_type_key.items() if tt == t)] for t in types},
            "unknown_in_place_signals": sorted({k for (t, k) in by_type_key if t == "unknown_in_place"}),
            "interventions": len(inter), "intervention_types": dict(Counter(r["derivation_type"] for r in inter)),
            "intervention_parents_per_signal_source": sorted(set(inter_parents.values())),
            "cal_split": {f"{s}|{c}": n for (s, c), n in sorted(cal.items())},
            "passed": len(der) == len(parents) and set(by_type_key) <= {(t, k) for t in generate.BASE_TYPES
                                                                        for k in library.TARGET_KEYS}
                      and all(k in unknown.MULTIPLET_TARGETS for (t, k) in by_type_key if t == "unknown_in_place")}
        # ---- Q9 states and B8 -------------------------------------------------------------------------------
        states = Counter()
        for sid in parents:
            for u in meta(h5, sid)["metabolites_used"]:
                if u["panel"]:
                    states[u["g1_state"]] += 1
        tot = sum(states.values())
        b8 = Counter((r["water_source"], r["b8_eligible"]) for r in prov)
        report["Q9_states_b8"] = {"parent_states": {k: v / tot for k, v in states.items()},
                                  "b8_by_background": {f"{s}|{e}": n for (s, e), n in sorted(b8.items())},
                                  "b8_refused_share": sum(r["b8_eligible"] != "True" for r in prov) / len(prov)}
        # ---- Q5 decoys against targets ------------------------------------------------------------------
        dev_t, dev_d, snr_t, snr_d, ph_t, ph_d, kf, comp_fwhm = [], [], [], [], [], [], [], []
        for r in prov:
            if r["derivation_type"] not in ("unknown_in_place", "competitor"):
                continue
            m, mp = meta(h5, int(r["spectrum_id"])), meta(h5, int(r["parent_spectrum_id"]))
            key = r["focal_target_key"]
            lo, hi = ctx.centre_support[key]
            half = (hi - lo) / 2
            ep = mp["endpoints"][key]
            dev_t.append((ep["centre_ppm"] - ep["prior_centre_ppm"]) / half)
            snr_t.append(np.log(ep["clean_max"] / mp["noise"]["sigma_target"]))
            hmdb, idx = key.split("__sig")[0], int(key.split("__sig")[1])
            sp = [s for u in mp["metabolites_used"] if u["hmdb_id"] == hmdb for s in u["signals"] if s["signal_index"] == idx][0]
            ph_t.append(sp["phase0_deg"] if sp["phase_applied"] else 0.0)
            for d in m["decoys_used"]:
                c = d["construction"]["centre_ppm"]
                dev_d.append((c - ctx.prior_centre[key]) / half)
                snr_d.append(np.log(d["clean_max"] / m["noise"]["sigma_target"]))
                s = d["signals"][0]
                ph_d.append(s["phase0_deg"] if s["phase_applied"] else 0.0)
                kf.append(d["width_factor"])
                if r["derivation_type"] == "competitor":
                    comp_fwhm.append(d["placement"]["distance_fwhm"])
        report["Q5_decoys"] = {
            "n_decoys": len(dev_d), "n_targets": len(dev_t),
            "ks_centre_deviation": float(stats.ks_2samp(dev_t, dev_d).pvalue) if dev_d else None,
            "ks_log_snr": float(stats.ks_2samp(snr_t, snr_d).pvalue) if snr_d else None,
            "ks_signal_phase0": float(stats.ks_2samp(ph_t, ph_d).pvalue) if ph_d else None,
            "phase_applied_share": [float(np.mean(np.asarray(ph_t) != 0)), float(np.mean(np.asarray(ph_d) != 0))],
            "width_factor_min_max": [min(kf), max(kf)] if kf else None,
            "competitor_distance_fwhm_max": max(comp_fwhm) if comp_fwhm else None,
            "rule": "unknown_in_place inherits the parent target's centre and height; competitor draws its centre from the "
                    "target's centre distribution within 2 FWHM and its height from 0.5-2 x the target"}
        # ---- Q6 citrate ---------------------------------------------------------------------------------------
        j = lib["entries"]["HMDB0000094"]["ab"]["j_hz"]
        worst_ab = 0.0
        for sid in parents[:200]:
            m = meta(h5, sid)
            cit = [u for u in m["metabolites_used"] if u["hmdb_id"] == "HMDB0000094"][0]
            pr = m["positions"]["params"]
            p4, w4, half = spin.ab_quartet(pr["citrate_nu0"], pr["citrate_d_hz"], j, lib["f_mhz"])
            for s in cit["signals"]:
                keep = half == (1 if s["signal_index"] == 0 else -1)
                move = next(u["position_move_ppm"] for u in m["metabolites_used"] if u["hmdb_id"] == "HMDB0000094")
                worst_ab = max(worst_ab, float(np.max(np.abs(np.sort(s["positions"]) - np.sort(p4[keep] + move)))))
        ham = spin.check_ab_against_hamiltonian(2.6204, 79.43, j, lib["f_mhz"])
        report["Q6_citrate"] = {"j_hz": j, "max_line_difference_ppm": worst_ab, "hamiltonian": ham,
                                "passed": worst_ab < 1e-12 and ham["max_position_diff_hz"] < 1e-6}
        # ---- Q7 interventions -------------------------------------------------------------------------------
        q7 = defaultdict(list)
        for r in inter:
            m, mp = meta(h5, int(r["spectrum_id"])), meta(h5, int(r["parent_spectrum_id"]))
            d, key, t = m["derivation"], r["focal_target_key"], r["derivation_type"]
            if t.startswith("move_"):
                q7["move_error_ppm"].append(abs(m["endpoints"][key]["centre_ppm"] - mp["endpoints"][key]["centre_ppm"] - d["move_ppm"]))
                q7["stress_test"].append(d["stress_test"])
            elif t.startswith("siblings_"):
                q7["siblings_changed"].append(len(d["siblings_changed"]))
            elif t == "copy_in_place":
                q7["copy_in_h"].append(m["decoys_used"][0]["in_h"])
            elif t in ("decoy_at_prior", "target_at_prior"):
                c = m["decoys_used"][0]["construction"]["centre_ppm"] if t == "decoy_at_prior" else m["endpoints"][key]["centre_ppm"]
                q7[f"{t}_distance_mppm"].append(abs(c - ctx.prior_centre[key]) * 1e3)
        report["Q7_interventions"] = {
            "move_max_error_ppm": max(q7["move_error_ppm"]) if q7["move_error_ppm"] else None,
            "stress_test_share": float(np.mean(q7["stress_test"])) if q7["stress_test"] else None,
            "siblings_changed_min": min(q7["siblings_changed"]) if q7["siblings_changed"] else None,
            "copies_in_h": any(q7["copy_in_h"]),
            "decoy_at_prior_max_mppm": max(q7["decoy_at_prior_distance_mppm"]) if q7["decoy_at_prior_distance_mppm"] else None,
            "target_at_prior_max_mppm": max(q7["target_at_prior_distance_mppm"]) if q7["target_at_prior_distance_mppm"] else None}
        # ---- Q8 determinism and versions --------------------------------------------------------------------
        plan = cli.build_plan(cfg, args.role, role_cfg, lib)
        same, compared = True, 0
        for pid in [parents[int(k)] for k in rng.permutation(len(parents))[:args.replay]]:
            P = generate.parent_state(ctx, args.role, pid, plan["background"][pid], plan["seed"])
            for sid, spec in [(pid, None)] + plan["records"][pid]:
                rec = generate.build_record(ctx, P, spec, sid, plan["cal"].get(pid), None)
                g = h5[spectrum_group_name(sid)]
                stored = meta(h5, sid)
                fresh = json.loads(json.dumps(rec["metadata"], default=float))
                stored_cmp = {k: v for k, v in stored.items() if k not in ("rop_fit", "b8")}
                same &= np.array_equal(rec["intensity"], g["intensity"][:]) and fresh == stored_cmp
                compared += 1
        v = manifest["versions"]
        h_doc = json.loads(Path(cfg["h_library"]).read_text())
        h_file = (Path(cfg["h_library"]).parent / (Path(cfg["h_library"]).name + ".sha256")).read_text().split()[0]
        report["Q8_determinism_versions"] = {
            "records_replayed": compared, "bit_identical": bool(same),
            "config_sha256": v["config_sha256"] == file_digest(args.config)["sha256"],
            "h_content_sha256": v["h_content_sha256"] == h_doc["content_sha256"],
            "h_file_sha256": hashlib.sha256(Path(cfg["h_library"]).read_bytes()).hexdigest() == h_file,
            "library_content_sha256": v["library_content_sha256"] == lib["content_sha256"],
            "records_carry_versions": all(meta(h5, s)["versions"] == v for s in list(meta_by_id)[:200])}
    return finish(args.out, report)


def finish(out: Path, report: dict) -> int:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"qc_{report['role']}.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    for k, v in report.items():
        if isinstance(v, dict):
            print(k, {kk: vv for kk, vv in v.items() if not isinstance(vv, (dict, list)) or kk in ("passed",)})
        elif report.get("closed"):
            print(k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())

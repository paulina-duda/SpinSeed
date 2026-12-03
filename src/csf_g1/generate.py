"""CSF-G1 record generator (recipe r1).

One record, in order (each random draw from its own stream, so changing one part never
moves another):
 1. background source of the role (equal shares) and a parameter row drawn uniformly
    from the sources of the same series (D9): TSP sigma/gamma, Lorentz increments, r and
    the measured positions all come from that one row (D2a);
 2. the parent composition. Rule `snr_loguniform_v1` (owner, 2026-10-21; recipe r2): every
    metabolite of the four CSF panels independently, the ten targets always, the others
    with the presence probability of their tier; a quantile per metabolite places the
    clean maximum of its strongest signal log-uniformly between SNR 3 and the TSP height
    (Rop), so no experimental profile is used. Rule `profile_anchor_v1` (trial r1): a new
    copula row plus the non-core panels of csf_c3, amounts from anchor heights, manual
    scales only when the config says so (provisional);
 3. proportion multipliers (lognormal, mean 1; ratio CV from the library) and amounts;
 4. states of the ten panel metabolites, 80/10/10 positive/trace/absent; a trace scales
    the whole metabolite to SNR_iso drawn log-uniformly in [0.5, 3];
 5. TSP centre within half a grid step, phase tier of csf_c3 with phi1 scaled to the
    10.8 ppm span, no sub-line phases;
 6. background from the level of the pre-state spectrum (D12), library statistics from
    train (D11); noise from the FID path at r x Rop (Rop: noise-free observed TSP max).
The saved axis is the generation axis minus the TSP centre (`reference_shift`), so T1
reconstructs every component from the metadata.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import wofz

from csf_g1 import evidence, library, noise, registry, render
from processing.signal_level import signal_heights, signal_level
from processing.water_scaling import rebuild_water, signal_scaled_water

STREAMS = {"row": 1, "composition": 2, "multipliers": 3, "state": 4, "physics": 5, "water": 6, "noise": 7}
STATES = ("positive", "trace", "absent")
ROI = (0.5, 4.2)
B8_POLICY = "g1-b8-warn-lower-sigma-v1"


def stream(seed: int, index: int, name: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(index), STREAMS[name]]))


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=float).encode()).hexdigest()


def plan(role_sources: list[str], count: int, seed: int) -> list[str]:
    """Background source of every record: equal shares (difference at most one), seeded order."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x504C414E]))
    base, extra = divmod(count, len(role_sources))
    lucky = set(rng.permutation(len(role_sources))[:extra].tolist())
    assignment = [s for k, s in enumerate(role_sources) for _ in range(base + (1 if k in lucky else 0))]
    return [assignment[i] for i in rng.permutation(count)]


class Context:
    """Everything a worker needs, loaded once."""

    def __init__(self, config: dict):
        self.config = config
        self.lib = json.loads(Path(config["library"]).read_text())
        self.rows = evidence.source_rows()
        self.pool = self.lib["pool"]
        self.reg = registry.by_id()
        self.series_sources = {s: [k for k, v in self.reg.items() if v["series"] == s] for s in registry.SERIES}
        self.axis = np.linspace(config["axis"]["ppm_min"], config["axis"]["ppm_max"], config["axis"]["n_points"])
        with h5py.File(config["background_library"], "r") as h5:
            self.bg_meta = json.loads(h5.attrs["library_metadata"])
            self.bg = {}
            for key in h5:
                meta = json.loads(h5[key].attrs["metadata"])
                self.bg[meta["source"]] = {"id": key, "ppm": h5[key]["ppm"][:], "water": h5[key]["water"][:],
                                           "metadata": meta}
        self.amplitude = self.bg_meta["amplitude"]
        # Level limits for the background amplitude (owner, 2026-10-21): the range of the
        # train sources' own levels, so the level x ratio model is not extrapolated.
        self.level_clip = None
        if config.get("background", {}).get("level_clip") == "train_range":
            levels = [e["metadata"]["level"] for e in self.bg.values() if e["metadata"]["role"] == "train"]
            self.level_clip = [float(min(levels)), float(max(levels))]
        self.rule = config.get("amounts", {}).get("rule", "profile_anchor_v1")
        self.scales = self._manual_scales() if config.get("manual_scales", {}).get("apply") else None
        if self.rule == "snr_loguniform_v1":
            presence = config["amounts"]["presence"]
            seen, self.universe = set(), []
            for tier in ("core", "high", "medium", "optional"):
                for row in library.panel_rows()[tier]:
                    hmdb = str(row["hmdb_id"]).strip().upper()
                    if not hmdb.startswith("HMDB") or hmdb in seen:
                        continue
                    if hmdb not in self.lib["entries"]:
                        raise KeyError(f"{hmdb} of panel {tier} is not in the library")
                    seen.add(hmdb)
                    self.universe.append({"hmdb_id": hmdb, "tier": tier, "target": hmdb in library.PANEL_METABOLITES,
                                          "presence": 1.0 if hmdb in library.PANEL_METABOLITES else float(presence[tier])})
            return
        elif self.rule != "profile_anchor_v1":
            raise ValueError(f"unknown amount rule {self.rule}")
        import pandas as pd
        self.profiles = pd.read_csv(config["profiles"], sep="\t")
        self.profile_cols = [c for c in self.profiles.columns if c not in ("sample_id", "composition_sha256")]
        self.profile_hmdb = [c.split("|")[0] for c in self.profile_cols]
        self.profile_ppm = {c.split("|")[0]: None for c in self.profile_cols}
        anchors = Path(config["profile_anchor_table"]).read_text().splitlines()[0].split(",")[1:]
        names = {c.split("|")[1].strip(): float(c.split("|")[0]) for c in anchors}
        for c in self.profile_cols:
            self.profile_ppm[c.split("|")[0]] = names[c.split("|")[1].strip()]
        self.noncore = []
        in_profile = set(self.profile_hmdb)
        for panel in ("high", "medium", "optional"):
            default = config["noncore_presence"][panel]
            for row in library.panel_rows()[panel]:
                hmdb = str(row["hmdb_id"]).strip().upper()
                if hmdb in in_profile or hmdb not in self.lib["entries"]:
                    continue
                prob = row.get("presence_prob")
                self.noncore.append({"hmdb_id": hmdb, "panel": panel, "presence": float(default if prob is None else prob),
                                     "h_min": float(row["anchor_height_min"]), "h_max": float(row["anchor_height_max"])})

    def _manual_scales(self) -> dict:
        import pandas as pd
        frame = pd.read_csv(self.config["manual_scales"]["path"], sep="\t")
        met, sig = {}, {}
        for _, r in frame.iterrows():
            hmdb = str(r["hmdb_id"]).strip().upper()
            value = float(r["scale_percent"]) / 100.0
            if pd.isna(r.get("signal_index")):
                met[hmdb] = value
            else:
                sig[(hmdb, int(r["signal_index"]))] = value
        return {"metabolite": met, "signal": sig}

    def anchor_signal(self, hmdb: str, signals: list[dict], anchor_ppm: float | None) -> int:
        entry = self.lib["entries"][hmdb]
        if hmdb in library.PANEL_ANCHOR_SIGNAL:
            return library.PANEL_ANCHOR_SIGNAL[hmdb]
        if hmdb == "HMDB0000122":
            return [s["signal_index"] for s in entry["signals"] if s.get("alpha_h1")][0]
        if anchor_ppm is None:     # non-core: the legacy max-peak line, as csf_c3 chose it
            best, best_score = None, -np.inf
            for s in entry["signals"]:
                for p, w in zip(s["positions"], s["weights"]):
                    if w > best_score:
                        best, best_score = s["signal_index"], w
            return int(best)
        dist = [abs(float(np.mean(s["positions"])) - anchor_ppm) for s in signals]
        return int(signals[int(np.argmin(dist))]["signal_index"])


def b8_policy(ref) -> dict:
    reasons = list(ref.reasons)
    lower_sigma_only = (reasons == ["width_boundary"] and ref.sigma <= 5e-5 * 1.01 and ref.sigma < .01 * .99
                        and 1e-10 < ref.gamma < .01 * .99 and np.isfinite(ref.height) and ref.height > 0)
    eligible = bool(ref.valid or lower_sigma_only)
    return {"valid": bool(ref.valid), "reasons": reasons, "eligible": eligible,
            "eligible_reasons": [] if eligible else reasons, "warnings": ["lower_sigma_boundary"] if lower_sigma_only else [],
            "policy_version": B8_POLICY}


def observed_max_analytic(positions, amplitudes, sigma, gamma, phi0_sig, phi1_sig, sig_applied, phi0_g, phi1_g,
                          pivot_sig, pivot_g, axis, x0) -> tuple[float, float]:
    """Continuous maximum of a phased line group near x0 (complex Voigt, phases as in T1)."""
    span, centre = axis[-1] - axis[0], (axis[0] + axis[-1]) / 2

    def value(x):
        z = (x - np.asarray(positions) + 1j * gamma) / (sigma * np.sqrt(2))
        c = np.sum(np.asarray(amplitudes) * wofz(z)) / (sigma * np.sqrt(2 * np.pi))
        phi = np.deg2rad(phi0_g + phi1_g * (x - (centre if pivot_g is None else pivot_g)) / span)
        if sig_applied:
            phi += np.deg2rad(phi0_sig + phi1_sig * (x - (centre if pivot_sig is None else pivot_sig)) / span)
        return float(np.real(c * np.exp(1j * phi)))

    res = minimize_scalar(lambda t: -value(t), bounds=(x0 - 0.0008, x0 + 0.0008), method="bounded",
                          options={"xatol": 1e-12})
    return -float(res.fun), float(res.x)


def generate(ctx: Context, role: str, index: int, background_source: str, profile_index: int, seed: int,
             fit_tsp=None) -> dict:
    cfg, lib = ctx.config, ctx.lib
    f_mhz = lib["f_mhz"]
    rng_row, rng_comp = stream(seed, index, "row"), stream(seed, index, "composition")
    rng_mult, rng_state = stream(seed, index, "multipliers"), stream(seed, index, "state")
    rng_phys, rng_water, rng_noise = stream(seed, index, "physics"), stream(seed, index, "water"), stream(seed, index, "noise")
    series = ctx.reg[background_source]["series"]
    candidates = ctx.series_sources[series]
    row_source = candidates[int(rng_row.integers(len(candidates)))]
    row = ctx.rows[row_source]
    params, param_source = render.position_params(lib, row)
    ref_inc, ref_used = evidence.reference_increment(row, ctx.pool["delta_class_median_hz"])

    # ---- composition (parent) ------------------------------------------------------
    targets = {}       # hmdb -> anchor height (TSP = 1e6), before states; None for the SNR rule
    origin = {}
    quantiles = {}
    if ctx.rule == "snr_loguniform_v1":
        prof = None
        for item in ctx.universe:            # two draws per metabolite, whether present or not
            draw, q = float(rng_comp.random()), float(rng_comp.random())
            if item["target"] or draw < item["presence"]:
                quantiles[item["hmdb_id"]] = q
                targets[item["hmdb_id"]] = None
                origin[item["hmdb_id"]] = {"source": f"tier_{item['tier']}", "presence_prob": item["presence"],
                                           "quantile": q, "anchor_ppm": None}
        parent_hash = sha256_json(sorted((h, f"{q:.12g}") for h, q in quantiles.items()))
    else:
        prof = ctx.profiles.iloc[profile_index]
    for col, hmdb in ([] if prof is None else zip(ctx.profile_cols, ctx.profile_hmdb)):
        value = float(prof[col])
        if value > 0 or hmdb in library.PANEL_METABOLITES:
            targets[hmdb] = value
            origin[hmdb] = {"source": "profile", "anchor_ppm": ctx.profile_ppm[hmdb]}
    for item in ([] if prof is None else ctx.noncore):
        present = bool(rng_comp.random() < item["presence"])
        height = float(np.exp(rng_comp.uniform(np.log(item["h_min"]), np.log(item["h_max"]))))
        if present:
            targets[item["hmdb_id"]] = height
            origin[item["hmdb_id"]] = {"source": f"panel_{item['panel']}", "anchor_ppm": None,
                                       "presence_prob": item["presence"]}
    if prof is not None:
        parent_hash = sha256_json(sorted((h, f"{v:.12g}") for h, v in targets.items()))
    scale_applied = {}
    if ctx.scales and prof is not None:
        for hmdb in list(targets):
            s = ctx.scales["metabolite"].get(hmdb, 1.0)
            if s != 1.0:
                targets[hmdb] *= s
                scale_applied[hmdb] = s

    # ---- signals, widths, multipliers, amounts --------------------------------------------
    comps = {}
    for hmdb in sorted(targets):
        entry = lib["entries"][hmdb]
        sigs = render.realize(entry, params, lib)
        cv = entry.get("proportion_cv_ratio")
        if cv and len(sigs) > 1:
            s = np.sqrt(np.log1p(cv ** 2)) / np.sqrt(2.0)
            mult = np.exp(rng_mult.normal(0.0, s, size=len(sigs)) - s * s / 2)
        else:
            mult = np.ones(len(sigs))
        for k, sig in enumerate(sigs):
            sig["multiplier"] = float(mult[k])
            sig["legacy_scale"] = float(ctx.scales["signal"].get((hmdb, sig["signal_index"]), 1.0)) \
                if ctx.scales and entry["model"] == "legacy" else 1.0
            sig["width"] = render.width(row, sig["delta_key"], ctx.pool, ref_inc, f_mhz)
        if ctx.rule == "snr_loguniform_v1":
            # strongest clean signal per unit amount; ROI for the targets, as for SNR_iso
            lo, hi = ROI if entry["panel"] else (None, None)
            a_idx, unit_max = None, -1.0
            for sig in sigs:
                amp = sig["weights"] * sig["multiplier"] * sig["legacy_scale"]
                m_, _ = render.clean_maximum(sig["positions"], amp, sig["width"]["sigma"], sig["width"]["gamma"], lo=lo, hi=hi)
                if m_ > unit_max:
                    a_idx, unit_max = int(sig["signal_index"]), m_
            comps[hmdb] = {"entry": entry, "signals": sigs, "anchor_signal": a_idx, "anchor_unit_max": unit_max,
                           "target_height": None, "amount_positive": None}
            continue
        a_idx = ctx.anchor_signal(hmdb, sigs, origin[hmdb]["anchor_ppm"])
        a_sig = [s for s in sigs if s["signal_index"] == a_idx][0]
        unit_max, _ = render.clean_maximum(a_sig["positions"], a_sig["weights"] * a_sig["multiplier"] * a_sig["legacy_scale"],
                                           a_sig["width"]["sigma"], a_sig["width"]["gamma"])
        comps[hmdb] = {"entry": entry, "signals": sigs, "anchor_signal": a_idx, "anchor_unit_max": unit_max,
                       "target_height": targets[hmdb], "amount_positive": targets[hmdb] / unit_max if targets[hmdb] > 0 else 0.0}

    # ---- physics: TSP, phase ----------------------------------------------------------
    step = (cfg["axis"]["ppm_max"] - cfg["axis"]["ppm_min"]) / (cfg["axis"]["n_points"] - 1)
    u = float(rng_phys.uniform(-step / 2, step / 2))
    tiers = cfg["phase"]["tiers"]
    draw = rng_phys.random()
    tier, acc = "none", 0.0
    for name in ("very_mild", "normal", "strong"):
        acc += tiers[name]["spectrum_prob"]
        if draw < acc:
            tier = name
            break
    t = tiers.get(tier, {})
    g0 = float(rng_phys.uniform(*t["global_phase0_range"])) if tier != "none" else 0.0
    g1 = float(rng_phys.uniform(*t["global_phase1_range"])) if tier != "none" else 0.0
    pivot = float(cfg["phase"]["pivot_ppm"])
    x = ctx.axis

    def signal_phase():
        if tier == "none" or rng_phys.random() >= t["signal_phase_chance"]:
            return False, 0.0, 0.0
        return True, float(rng_phys.uniform(*t["signal_phase0_range"])), float(rng_phys.uniform(*t["signal_phase1_range"]))

    tsp_entry = lib["entries"]["TSP-d4"]
    tsp_sig = render.realize(tsp_entry, params, lib)[0]
    tsp_w = render.width(row, "tsp", ctx.pool, ref_inc, f_mhz)
    tsp_unit, _ = render.clean_maximum(tsp_sig["positions"], tsp_sig["weights"], tsp_w["sigma"], tsp_w["gamma"])
    c_tsp = 1e6 / tsp_unit
    tsp_phase = signal_phase()
    tsp_profile = render.lines(x, tsp_sig["positions"] + u, tsp_sig["weights"] * c_tsp, tsp_w["gamma"], tsp_w["sigma"])
    if tsp_phase[0]:
        tsp_profile = render.phase(tsp_profile, x, tsp_phase[1], tsp_phase[2], pivot)

    # unit profiles per metabolite (signal phases inside, global phase later)
    for hmdb, comp in comps.items():
        prof_m = np.zeros_like(x)
        for sig in comp["signals"]:
            ph = signal_phase()
            sig["phase"] = ph
            amp = sig["weights"] * sig["multiplier"] * sig["legacy_scale"]
            p = render.lines(x, sig["positions"] + u, amp, sig["width"]["gamma"], sig["width"]["sigma"])
            if ph[0]:
                p = render.phase(p, x, ph[1], ph[2], pivot)
            prof_m += p
        comp["unit_profile"] = prof_m

    tsp_observed = render.phase(tsp_profile, x, g0, g1, pivot)
    i0 = int(np.argmax(np.where(np.abs(x - u) <= 0.02, tsp_observed, -np.inf)))
    amps_tsp = tsp_sig["weights"] * c_tsp
    rop_clean, rop_at = observed_max_analytic(tsp_sig["positions"] + u, amps_tsp, tsp_w["sigma"], tsp_w["gamma"],
                                              tsp_phase[1], tsp_phase[2], tsp_phase[0], g0, g1, pivot, pivot, x, x[i0])
    rop_clean = max(rop_clean, float(tsp_observed[i0]))
    sigma_noise = float(row["r"]) * rop_clean
    if ctx.rule == "snr_loguniform_v1":
        am = cfg["amounts"]
        lo_snr, hi_snr = float(am["snr_min"]), float(am["cap_over_rop"]) * rop_clean / sigma_noise
        for hmdb, comp in comps.items():
            snr = float(np.exp(np.log(lo_snr) + quantiles[hmdb] * (np.log(hi_snr) - np.log(lo_snr))))
            comp["snr_positive"] = snr
            comp["target_height"] = snr * sigma_noise
            comp["amount_positive"] = comp["target_height"] / comp["anchor_unit_max"]

    # ---- states ---------------------------------------------------------------------
    probs = cfg["states"]["probabilities"]
    lo_snr, hi_snr = cfg["states"]["trace_snr_range"]
    states = {}
    for hmdb in sorted(library.PANEL_METABOLITES):
        k = int(rng_state.choice(3, p=[probs[s] for s in STATES]))
        snr = float(np.exp(rng_state.uniform(np.log(lo_snr), np.log(hi_snr))))
        states[hmdb] = {"state": STATES[k], "snr_target": snr if STATES[k] == "trace" else None}
    for hmdb, comp in comps.items():
        st = states.get(hmdb, {"state": "positive"})["state"]
        comp["state"] = st
        if st == "positive":
            comp["amount"] = comp["amount_positive"]
        elif st == "absent":
            comp["amount"] = 0.0
        else:
            unit_snr = 0.0
            for sig in comp["signals"]:
                amp = sig["weights"] * sig["multiplier"] * sig["legacy_scale"]
                m, _ = render.clean_maximum(sig["positions"], amp, sig["width"]["sigma"], sig["width"]["gamma"],
                                            lo=ROI[0], hi=ROI[1])
                unit_snr = max(unit_snr, m)
            comp["unit_snr_max"] = unit_snr
            comp["amount"] = states[hmdb]["snr_target"] * sigma_noise / unit_snr

    pre = tsp_profile.copy()
    fin = tsp_profile.copy()
    for comp in comps.values():
        pre += comp["amount_positive"] * comp["unit_profile"]
        fin += comp["amount"] * comp["unit_profile"]
    pre_observed = render.phase(pre, x, g0, g1, pivot)
    signal = render.phase(fin, x, g0, g1, pivot)
    x_saved = x - u

    # ---- background (D11, D12) and noise ------------------------------------------------
    entry_bg = ctx.bg[background_source]
    level_signal, level_raw = pre_observed, None
    if ctx.level_clip is not None:
        level_raw = signal_level(signal_heights(x_saved, pre_observed), ctx.amplitude["reference_heights"])
        level_signal = pre_observed * (float(np.clip(level_raw, *ctx.level_clip)) / level_raw)
    water, wmeta = signal_scaled_water(x_saved, entry_bg, ctx.amplitude, level_signal, rng_water,
                                       warp_strength=cfg["background"]["warp_strength"],
                                       warp_knots=cfg["background"]["warp_knots"],
                                       tilt_range=cfg["background"]["tilt_range"],
                                       ratio_range=ctx.amplitude["ratio_range"])
    if level_raw is not None:
        wmeta["signal_level_unclipped"] = float(level_raw)
        wmeta["level_clip"] = ctx.level_clip
    src_meta = ctx.reg[row_source]
    acq = cfg["acquisition"][src_meta["series"]]
    nz, nmeta = noise.record_noise(rng_noise, x, acq["offset_ppm"], acq["sf_mhz"], sigma_noise)
    intensity = signal + water + nz

    # ---- metadata (T1 contract) --------------------------------------------------------------
    def t1_signal(sig, amp_scale, ph, hmdb):
        n = len(sig["positions"])
        return {
            "signal_index": int(sig["signal_index"]), "amplitude_rule": "legacy_weight",
            "positions": [float(p) for p in sig["positions"]], "heights": [float(w) for w in sig["weights"]],
            "multiplet_subpeak_balance_factors": [], "peak_height_normalization": 1.0, "intensity": 1.0,
            "manual_signal_scale_factor": float(amp_scale), "sigma": float(sig["width"]["sigma"]) if "width" in sig else None,
            "gamma": float(sig["width"]["gamma"]) if "width" in sig else None,
            "phase_applied": bool(ph[0]), "phase0_deg": float(ph[1]), "phase1_deg": float(ph[2]),
            "phase_pivot_ppm": pivot, "global_phase0_deg": g0, "global_phase1_deg": g1, "global_phase_pivot_ppm": pivot,
            "multiplet_artifact_applied": False, "multiplet_subpeak_flip_applied": False,
            "multiplet_ripple_applied": False, "multiplet_phase0_deg": 0.0, "multiplet_phase1_deg": 0.0,
            "multiplet_subpeak_flip_indices": [], "multiplet_subpeak_flip_phase0_deg": 0.0,
            "subpeak_phase0_deg": [0.0] * n, "subpeak_shifts_ppm": [], "multiplet_ripple_amp": 0.0,
            "multiplet_ripple_freq": 0.0, "multiplet_ripple_width": 0.0, "multiplet_ripple_phase_deg": 0.0,
            "label": sig.get("label", ""), "status": sig.get("status"),
            "width_level": sig["width"]["level"] if "width" in sig else None,
            "lorentz_increment_hz": sig["width"]["delta_hz"] if "width" in sig else None,
            "target_key": f"{hmdb}__sig{int(sig['signal_index'])}" if f"{hmdb}__sig{int(sig['signal_index'])}" in library.TARGET_KEYS else None,
        }

    used = []
    endpoints = {}
    for hmdb, comp in sorted(comps.items()):
        entry = comp["entry"]
        sigs_meta = []
        for sig in comp["signals"]:
            sigs_meta.append(t1_signal(sig, sig["multiplier"] * sig["legacy_scale"], sig["phase"], hmdb))
            key = f"{hmdb}__sig{sig['signal_index']}"
            if key in library.TARGET_KEYS:
                amp = sig["weights"] * sig["multiplier"] * sig["legacy_scale"] * comp["amount"]
                clean, at = render.clean_maximum(sig["positions"], amp, sig["width"]["sigma"], sig["width"]["gamma"])
                endpoints[key] = {"clean_max": clean, "clean_max_ppm": at, "over_rop_clean": clean / rop_clean}
        used.append({
            "hmdb_id": hmdb, "name": entry["name"], "concentration": float(comp["amount"]), "signals": sigs_meta,
            "g1_state": comp["state"], "panel": bool(entry["panel"]), "library_status": entry["status"],
            "component_role": "target_metabolite" if entry["panel"] else "interferent",
            "anchor_height_target": float(comp["target_height"]), "anchor_signal_index": int(comp["anchor_signal"]),
            "anchor_unit_clean_max": float(comp["anchor_unit_max"]), "amount_positive": float(comp["amount_positive"]),
            "manual_scale_applied": scale_applied.get(hmdb), "origin": origin[hmdb],
            "snr_positive_target": comp.get("snr_positive"),
            "trace_snr_target": states.get(hmdb, {}).get("snr_target"), "unit_snr_max": comp.get("unit_snr_max"),
        })
    tsp_meta = t1_signal({**tsp_sig, "width": tsp_w}, 1.0, tsp_phase, "TSP-d4")
    standard = {"hmdb_id": "TSP-d4", "name": "TSP-d4", "concentration": float(c_tsp), "standard": True,
                "component_role": "standard", "signals": [tsp_meta]}
    final_hash = sha256_json(sorted((u_["hmdb_id"], f"{u_['concentration']:.12g}") for u_ in used))
    meta = {
        "spectrum_id": int(index), "record_id": f"{cfg['dataset_id']}:{role}:{index:06d}", "dataset_id": cfg["dataset_id"],
        "recipe_id": cfg["recipe_id"], "role": role, "parent_id": f"{cfg['dataset_id']}:{role}:{index:06d}",
        "amount_rule": ctx.rule,
        "profile_id": None if prof is None else str(prof["sample_id"]),
        "profile_row": None if prof is None else int(profile_index),
        "parent_composition_sha256": parent_hash,
        "profile_table_composition_sha256": None if prof is None else str(prof["composition_sha256"]),
        "final_composition_sha256": final_hash,
        "genealogy_status": "new_copula_draw" if prof is not None else "new_independent_draw_no_profile",
        "water_source": background_source, "background_series": series, "row_source": row_source,
        "row_tsp_class": row["tsp_class"], "row_provisional": bool(row["provisional"]),
        "position_sources": param_source, "reference_increment_hz": ref_inc, "reference_increment_terms": ref_used,
        "use_nh_amplitude": False, "reference_scale_factor": 1.0, "reference_shift": u,
        "metabolites_used": used, "standard_used": standard, "states": states,
        "phase": {"tier": tier, "global_phase0_deg": g0, "global_phase1_deg": g1, "pivot_ppm_generation_frame": pivot},
        "rop_clean": rop_clean, "rop_clean_ppm_generation": rop_at, "noise": {**nmeta, "r": float(row["r"]),
                                                                              "r_rule": row["r_rule"]},
        "water": {**wmeta, "library_entry": entry_bg["id"], "source": background_source,
                  "level_from": "pre-state spectrum (D12)"},
        "endpoints": endpoints, "seed": int(seed),
        "streams": {k: [int(seed), int(index), v] for k, v in STREAMS.items()},
    }
    if fit_tsp is not None:
        try:
            ref = fit_tsp(x_saved, intensity)
            meta["rop_fit"] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in ref.to_dict().items()}
            meta["b8"] = b8_policy(ref)
        except Exception as error:      # recorded, never retried silently
            meta["rop_fit"] = {"status": "failed", "message": f"{type(error).__name__}: {error}"}
            meta["b8"] = {"valid": False, "reasons": ["fit_failed"], "eligible": False,
                          "eligible_reasons": ["fit_failed"], "warnings": [], "policy_version": B8_POLICY}
    return {"ppm": x_saved, "intensity": intensity, "water": water, "noise": nz, "metadata": meta,
            "pre_state_level_check": float(signal_heights(x_saved, pre_observed)["lactate"])}


def rebuild_background(ctx: Context, meta: dict, ppm: np.ndarray) -> np.ndarray:
    return rebuild_water(ppm, ctx.bg[meta["water"]["source"]], meta["water"])

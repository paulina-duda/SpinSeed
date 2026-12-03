"""CSF-G2 record generator (recipe r1): parents, the derivative bank and the intervention bank.

A parent follows csf_g1_r2 (src/csf_g1/generate.py) with three changes: positions come from
the G2 position model (src/csf_g2/positions.py) instead of the row's discrete values and
library constants; the states of the ten panel metabolites are 70/10/20
positive/trace/absent; background amplitude statistics and the level clip come from the
seven G2 train sources. Every draw has its own seed sequence [seed, index, stream, RECIPE_TAG].

A derivative is its parent with one change and the parent's background and noise arrays:
- base bank (every parent, one derivative): remove_metabolite, unknown_in_place (multiplet
  targets only) or competitor;
- intervention bank (32 parents per target signal in dev_select and test): six whole-metabolite
  moves, weakened or removed siblings outside the target window, whole-metabolite amount x0.5
  and x2, an exact copy of the target signal in its place, a distinguishable UNKNOWN at the
  prior, and the target moved to its prior.
The record axis is the generation axis minus the TSP centre (`reference_shift`), so T1
rebuilds every component, decoys included, from the metadata.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from csf_g1 import evidence, library, noise, registry, render
from csf_g1 import background as g1_background
from csf_g1.generate import B8_POLICY, b8_policy, observed_max_analytic
from csf_g2 import CONTRACT_ID, RECIPE_TAG, positions, roles, unknown
from processing.signal_level import signal_heights, signal_level
from processing.water_scaling import rebuild_water, signal_scaled_water

STREAMS = {"row": 1, "composition": 2, "multipliers": 3, "state": 4, "physics": 5, "water": 6, "noise": 7,
           "positions": 8, "bank": 9}
STATES = ("positive", "trace", "absent")
ROI = (0.5, 4.2)
MOVES_MPPM = (-6.0, -3.5, -1.0, 1.0, 3.5, 6.0)
INTERVENTION_TYPES = tuple(f"move_{m:+g}mppm" for m in MOVES_MPPM) + (
    "siblings_weakened", "siblings_removed", "amount_x0.5", "amount_x2", "copy_in_place", "decoy_at_prior",
    "target_at_prior")
BASE_TYPES = ("remove_metabolite", "unknown_in_place", "competitor")


def stream(seed: int, index: int, name: str, *extra: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(index), STREAMS[name], RECIPE_TAG,
                                                         *[int(e) for e in extra]]))


def seed_spec(seed: int, index: int, name: str, *extra: int) -> list[int]:
    return [int(seed), int(index), STREAMS[name], RECIPE_TAG, *[int(e) for e in extra]]


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=float).encode()).hexdigest()


def voigt_fwhm(sigma: float, gamma: float) -> float:
    fg, fl = 2.0 * sigma * np.sqrt(2.0 * np.log(2.0)), 2.0 * gamma
    return float(0.5346 * fl + np.sqrt(0.2166 * fl * fl + fg * fg))


def draw_states(rng: np.random.Generator, cfg: dict) -> dict:
    """States of the ten panel metabolites, in the order of csf_g1_r2 (also used by the bank planner)."""
    probs = cfg["states"]["probabilities"]
    lo, hi = cfg["states"]["trace_snr_range"]
    out = {}
    for hmdb in sorted(library.PANEL_METABOLITES):
        k = int(rng.choice(3, p=[probs[s] for s in STATES]))
        snr = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        out[hmdb] = {"state": STATES[k], "snr_target": snr if STATES[k] == "trace" else None}
    return out


def background_statistics(bg: dict) -> tuple[dict, list[float], dict]:
    """D11 amplitude statistics and the level clip recomputed for the G2 train sources (metadata only)."""
    rows = [{"source": e["metadata"]["source"], "role": roles.role_of(e["metadata"]["source"]),
             "heights": e["metadata"]["heights"], "anchor": e["metadata"]["anchor"]} for e in bg.values()]
    amplitude = g1_background.amplitude_statistics(rows)
    levels = [r["level"] for r in rows if r["role"] == "train"]
    per_source = {r["source"]: {"role": r["role"], "level": r["level"], "ratio": r["ratio"]} for r in rows}
    return amplitude, [float(min(levels)), float(max(levels))], per_source


class CentreTable:
    """Distribution of a target signal's centre under the position model (inverse CDF sampling)."""

    def __init__(self, values: np.ndarray):
        self.values = np.sort(np.asarray(values, dtype=float))
        self.q = (np.arange(self.values.size) + 0.5) / self.values.size

    def cdf(self, t: float) -> float:
        return float(np.interp(t, self.values, self.q, left=0.0, right=1.0))

    def ppf(self, v: float) -> float:
        return float(np.interp(v, self.q, self.values))


class Context:
    """Everything a worker needs, loaded once."""

    def __init__(self, config: dict):
        self.config = config
        self.lib = json.loads(Path(config["library"]).read_text())
        self.f_mhz = float(self.lib["f_mhz"])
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
        self.amplitude, self.level_clip, self.bg_levels = background_statistics(self.bg)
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
        self.model = positions.PositionModel(self.lib, self.rows)
        self.prior_params, self.prior_legacy = self.model.centre()
        self.targets = {k: (k.split("__sig")[0], int(k.split("__sig")[1])) for k in library.TARGET_KEYS}
        self.prior_centre, self.centre_support = {}, {}
        for key, (hmdb, idx) in self.targets.items():
            sig = [s for s in positions.realize(self.lib["entries"][hmdb], self.prior_params, self.lib, self.prior_legacy)
                   if s["signal_index"] == idx][0]
            self.prior_centre[key] = float(np.average(sig["positions"], weights=sig["weights"]))
        self.centre_tables = self._centre_tables()
        for key, table in self.centre_tables.items():
            self.centre_support[key] = [float(table.values[0]), float(table.values[-1])]
        self.h = None
        if config.get("h_library") and Path(config["h_library"]).is_file():
            h = json.loads(Path(config["h_library"]).read_text())
            self.h = {"h_id": h["h_id"], "content_sha256": h["content_sha256"], "path": str(config["h_library"])}
        self.versions = dict(config.get("_versions", {}))

    def _centre_tables(self, n: int = 40000) -> dict[str, CentreTable]:
        """Per target signal: centre distribution, analytic through its parameter, Monte Carlo for citrate."""
        rng = np.random.default_rng(np.random.SeedSequence([20261026, RECIPE_TAG, 0x43454E54]))
        v = (np.arange(n) + 0.5) / n
        out = {}
        for key, (hmdb, idx) in self.targets.items():
            entry = self.lib["entries"][hmdb]
            sig = [s for s in entry["signals"] if s["signal_index"] == idx][0]
            if sig["pattern"] in ("ab_upper", "ab_lower"):
                continue
            param = sig["position_param"]
            if param in self.model.marginals:
                m = self.model.marginals[param]
                values = self.prior_centre[key] + (m.ppf(v) - m.c)
            elif param in positions.FOLLOW:
                m = self.model.marginals[positions.FOLLOW[param]]
                values = self.prior_centre[key] + (m.ppf(v) - m.c)
            else:
                spec = [s for s in self.model.assumed.values() if param in s["params"]][0]
                values = self.prior_centre[key] + spec["marginal"].ppf(v)
            out[key] = CentreTable(values)
        j, f = float(self.lib["entries"]["HMDB0000094"]["ab"]["j_hz"]), self.f_mhz
        q = self.model.copula.sample(n, rng)
        nu0 = self.model.marginals["citrate_nu0"].ppf(q["citrate_nu0"])
        d = self.model.marginals["citrate_d_hz"].ppf(q["citrate_d_hz"])
        half = (d - j * j / d) / (2.0 * f)
        out["HMDB0000094__sig0"] = CentreTable(nu0 + half)
        out["HMDB0000094__sig1"] = CentreTable(nu0 - half)
        return out


# ---- the parent -------------------------------------------------------------------------------

def parent_state(ctx: Context, role: str, index: int, background_source: str, seed: int) -> dict:
    cfg, lib, f_mhz = ctx.config, ctx.lib, ctx.f_mhz
    rng_row, rng_comp = stream(seed, index, "row"), stream(seed, index, "composition")
    rng_mult, rng_state = stream(seed, index, "multipliers"), stream(seed, index, "state")
    rng_phys, rng_water, rng_noise = stream(seed, index, "physics"), stream(seed, index, "water"), stream(seed, index, "noise")
    rng_pos = stream(seed, index, "positions")
    series = ctx.reg[background_source]["series"]
    candidates = ctx.series_sources[series]
    row_source = candidates[int(rng_row.integers(len(candidates)))]
    row = ctx.rows[row_source]
    params, legacy_t, pos_meta = ctx.model.draw(rng_pos)
    ref_inc, ref_used = evidence.reference_increment(row, ctx.pool["delta_class_median_hz"])

    quantiles, origin = {}, {}
    for item in ctx.universe:            # two draws per metabolite, whether present or not
        draw, q = float(rng_comp.random()), float(rng_comp.random())
        if item["target"] or draw < item["presence"]:
            quantiles[item["hmdb_id"]] = q
            origin[item["hmdb_id"]] = {"source": f"tier_{item['tier']}", "presence_prob": item["presence"],
                                       "quantile": q, "anchor_ppm": None}
    parent_hash = sha256_json(sorted((h, f"{q:.12g}") for h, q in quantiles.items()))

    comps = {}
    for hmdb in sorted(quantiles):
        entry = lib["entries"][hmdb]
        sigs = positions.realize(entry, params, lib, legacy_t)
        param_of = {s_["signal_index"]: s_.get("position_param") for s_ in entry["signals"]}
        for sig in sigs:
            sig["position_param"] = param_of.get(sig["signal_index"])
        cv = entry.get("proportion_cv_ratio")
        if cv and len(sigs) > 1:
            s = np.sqrt(np.log1p(cv ** 2)) / np.sqrt(2.0)
            mult = np.exp(rng_mult.normal(0.0, s, size=len(sigs)) - s * s / 2)
        else:
            mult = np.ones(len(sigs))
        lo, hi = ROI if entry["panel"] else (None, None)
        a_idx, unit_max = None, -1.0
        for k, sig in enumerate(sigs):
            sig["multiplier"] = float(mult[k])
            sig["width"] = render.width(row, sig["delta_key"], ctx.pool, ref_inc, f_mhz)
            m_, _ = render.clean_maximum(sig["positions"], sig["weights"] * sig["multiplier"], sig["width"]["sigma"],
                                         sig["width"]["gamma"], lo=lo, hi=hi)
            if m_ > unit_max:
                a_idx, unit_max = int(sig["signal_index"]), m_
        comps[hmdb] = {"entry": entry, "signals": sigs, "anchor_signal": a_idx, "anchor_unit_max": unit_max}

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

    def signal_phase(rng=rng_phys):
        if tier == "none" or rng.random() >= t["signal_phase_chance"]:
            return False, 0.0, 0.0
        return True, float(rng.uniform(*t["signal_phase0_range"])), float(rng.uniform(*t["signal_phase1_range"]))

    tsp_entry = lib["entries"]["TSP-d4"]
    tsp_sig = render.realize(tsp_entry, params, lib)[0]
    tsp_w = render.width(row, "tsp", ctx.pool, ref_inc, f_mhz)
    tsp_unit, _ = render.clean_maximum(tsp_sig["positions"], tsp_sig["weights"], tsp_w["sigma"], tsp_w["gamma"])
    c_tsp = 1e6 / tsp_unit
    tsp_phase = signal_phase()
    tsp_profile = render.lines(x, tsp_sig["positions"] + u, tsp_sig["weights"] * c_tsp, tsp_w["gamma"], tsp_w["sigma"])
    if tsp_phase[0]:
        tsp_profile = render.phase(tsp_profile, x, tsp_phase[1], tsp_phase[2], pivot)

    for hmdb, comp in comps.items():
        for sig in comp["signals"]:
            ph = signal_phase()
            sig["phase"] = ph
            sig["profile"] = signal_profile(x, sig["positions"] + u, sig["weights"] * sig["multiplier"], sig["width"],
                                            ph, pivot)

    tsp_observed = render.phase(tsp_profile, x, g0, g1, pivot)
    i0 = int(np.argmax(np.where(np.abs(x - u) <= 0.02, tsp_observed, -np.inf)))
    amps_tsp = tsp_sig["weights"] * c_tsp
    rop_clean, rop_at = observed_max_analytic(tsp_sig["positions"] + u, amps_tsp, tsp_w["sigma"], tsp_w["gamma"],
                                              tsp_phase[1], tsp_phase[2], tsp_phase[0], g0, g1, pivot, pivot, x, x[i0])
    rop_clean = max(rop_clean, float(tsp_observed[i0]))
    sigma_noise = float(row["r"]) * rop_clean
    am = cfg["amounts"]
    lo_snr, hi_snr = float(am["snr_min"]), float(am["cap_over_rop"]) * rop_clean / sigma_noise
    for hmdb, comp in comps.items():
        snr = float(np.exp(np.log(lo_snr) + quantiles[hmdb] * (np.log(hi_snr) - np.log(lo_snr))))
        comp["snr_positive"] = snr
        comp["target_height"] = snr * sigma_noise
        comp["amount_positive"] = comp["target_height"] / comp["anchor_unit_max"]

    states = draw_states(rng_state, cfg)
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
                m, _ = render.clean_maximum(sig["positions"], sig["weights"] * sig["multiplier"], sig["width"]["sigma"],
                                            sig["width"]["gamma"], lo=ROI[0], hi=ROI[1])
                unit_snr = max(unit_snr, m)
            comp["unit_snr_max"] = unit_snr
            comp["amount"] = states[hmdb]["snr_target"] * sigma_noise / unit_snr

    pre = tsp_profile.copy()
    for comp in comps.values():
        for sig in comp["signals"]:
            pre += comp["amount_positive"] * sig["profile"]
    pre_observed = render.phase(pre, x, g0, g1, pivot)
    x_saved = x - u

    entry_bg = ctx.bg[background_source]
    level_raw = signal_level(signal_heights(x_saved, pre_observed), ctx.amplitude["reference_heights"])
    level_signal = pre_observed * (float(np.clip(level_raw, *ctx.level_clip)) / level_raw)
    water, wmeta = signal_scaled_water(x_saved, entry_bg, ctx.amplitude, level_signal, rng_water,
                                       warp_strength=cfg["background"]["warp_strength"],
                                       warp_knots=cfg["background"]["warp_knots"],
                                       tilt_range=cfg["background"]["tilt_range"],
                                       ratio_range=ctx.amplitude["ratio_range"])
    wmeta["signal_level_unclipped"] = float(level_raw)
    wmeta["level_clip"] = ctx.level_clip
    acq = cfg["acquisition"][ctx.reg[row_source]["series"]]
    nz, nmeta = noise.record_noise(rng_noise, x, acq["offset_ppm"], acq["sf_mhz"], sigma_noise)
    return {
        "role": role, "index": int(index), "seed": int(seed), "background_source": background_source, "series": series,
        "row_source": row_source, "row": row, "params": params, "legacy_t": legacy_t, "pos_meta": pos_meta,
        "ref_inc": ref_inc, "ref_used": ref_used, "origin": origin, "quantiles": quantiles, "parent_hash": parent_hash,
        "comps": comps, "u": u, "tier": tier, "tier_params": t, "g0": g0, "g1": g1, "pivot": pivot,
        "tsp_sig": tsp_sig, "tsp_w": tsp_w, "c_tsp": c_tsp, "tsp_phase": tsp_phase, "tsp_profile": tsp_profile,
        "rop_clean": rop_clean, "rop_at": rop_at, "sigma_noise": sigma_noise, "states": states, "x_saved": x_saved,
        "water": water, "wmeta": wmeta, "entry_bg": entry_bg, "noise": nz, "nmeta": nmeta,
        "pre_state_level": float(signal_heights(x_saved, pre_observed)["lactate"]),
    }


def signal_profile(x, positions_u, amplitudes, width: dict, ph, pivot: float) -> np.ndarray:
    p = render.lines(x, positions_u, amplitudes, width["gamma"], width["sigma"])
    if ph[0]:
        p = render.phase(p, x, ph[1], ph[2], pivot)
    return p


# ---- derivatives ---------------------------------------------------------------------------------

def focal_signal(P: dict, key: str) -> dict:
    hmdb, idx = key.split("__sig")[0], int(key.split("__sig")[1])
    return [s for s in P["comps"][hmdb]["signals"] if s["signal_index"] == idx][0]


def signal_centre(sig: dict, move: float = 0.0) -> float:
    return float(np.average(sig["positions"], weights=sig["weights"])) + move


def focal_height(P: dict, key: str) -> float:
    """Clean maximum of the target signal in the parent (its amount, multiplier and width)."""
    hmdb = key.split("__sig")[0]
    sig = focal_signal(P, key)
    amount = P["comps"][hmdb]["amount"]
    h, _ = render.clean_maximum(sig["positions"], sig["weights"] * sig["multiplier"] * amount, sig["width"]["sigma"],
                                sig["width"]["gamma"])
    return float(h)


def make_decoy(ctx: Context, P: dict, key: str, kind: str, centre: float, height: float, rng: np.random.Generator,
               bank: str, bank_type: str, placement: dict) -> dict:
    """An UNKNOWN (or the exact copy) imitating target `key`, rendered with its own phase."""
    sig = focal_signal(P, key)
    if kind == "copy":
        pos, w = np.asarray(sig["positions"], dtype=float), np.asarray(sig["weights"], dtype=float) * sig["multiplier"]
        width, ph, k = dict(sig["width"]), sig["phase"], 1.0
        info = {"construction": "copy", "centre_ppm": signal_centre(sig)}
    else:
        pos, w, info = unknown.variant_for(key, sig["positions"], sig["weights"] * sig["multiplier"], centre, rng,
                                           ctx.f_mhz)
        k = float(rng.uniform(*unknown.WIDTH_RANGE))
        width = {"sigma": sig["width"]["sigma"] * k, "gamma": sig["width"]["gamma"] * k,
                 "delta_hz": None, "level": f"decoy_x{k:.4f}_of_{sig['width']['level']}", "admissible": True}
        t = P["tier_params"]
        if P["tier"] == "none" or rng.random() >= t["signal_phase_chance"]:
            ph = (False, 0.0, 0.0)
        else:
            ph = (True, float(rng.uniform(*t["signal_phase0_range"])), float(rng.uniform(*t["signal_phase1_range"])))
    unit, unit_at = render.clean_maximum(pos, w, width["sigma"], width["gamma"])
    amount = height / unit if unit > 0 else 0.0
    profile = signal_profile(ctx.axis, pos + P["u"], w, width, ph, P["pivot"])
    return {"key": key, "kind": kind, "positions": pos, "weights": w, "width": width, "phase": ph, "amount": amount,
            "profile": profile, "info": info, "width_factor": k, "bank": bank, "bank_type": bank_type,
            "placement": placement, "clean_max": float(height), "clean_max_ppm": float(unit_at)}


def apply_change(ctx: Context, P: dict, spec: dict) -> dict:
    """The record's changes relative to the parent, ready for rendering and metadata."""
    change = {"removed": set(), "amount_factor": {}, "signal_scale": {}, "move": {}, "decoys": [], "detail": {}}
    if spec is None:
        return change
    key, kind = spec["focal"], spec["type"]
    hmdb = key.split("__sig")[0]
    rng = stream(P["seed"], P["index"], "bank", spec["slot"])
    sig = focal_signal(P, key)
    centre = signal_centre(sig)
    h_t = focal_height(P, key)
    detail = {"focal_centre_ppm": centre, "focal_clean_max": h_t, "focal_snr": h_t / P["sigma_noise"]}
    if kind == "remove_metabolite":
        change["removed"].add(hmdb)
    elif kind == "unknown_in_place":
        change["removed"].add(hmdb)
        change["decoys"].append(make_decoy(ctx, P, key, "variant", centre, h_t, rng, spec["bank"], kind,
                                           {"rule": "parent target centre and clean maximum"}))
    elif kind == "competitor":
        fwhm = voigt_fwhm(sig["width"]["sigma"], sig["width"]["gamma"])
        table = ctx.centre_tables[key]
        lo, hi = table.cdf(centre - 2 * fwhm), table.cdf(centre + 2 * fwhm)
        c = table.ppf(float(rng.uniform(lo, hi)))
        rop = P["rop_clean"]
        top = min(2.0 * h_t, rop)
        h = float(np.exp(rng.uniform(np.log(0.5 * h_t), np.log(top)))) if top > 0.5 * h_t else top
        d = make_decoy(ctx, P, key, "variant", c, h, rng, spec["bank"], kind,
                       {"rule": "target centre distribution within 2 FWHM of the target; height ratio log-U(0.5, 2), "
                                "cap Rop", "fwhm_ppm": fwhm, "distance_ppm": c - centre,
                        "distance_fwhm": abs(c - centre) / fwhm, "height_ratio": h / h_t if h_t > 0 else None})
        change["decoys"].append(d)
    elif kind.startswith("move_"):
        delta = float(kind[5:-4]) * positions.MPPM
        change["move"][hmdb] = delta
        lo, hi = ctx.centre_support[key]
        detail.update({"move_ppm": delta, "moved_centre_ppm": centre + delta,
                       "outside_support": not (lo <= centre + delta <= hi)})
    elif kind in ("siblings_weakened", "siblings_removed"):
        factor = ctx.config["banks"]["intervention"]["sibling_weaken_factor"] if kind == "siblings_weakened" else 0.0
        margin = ctx.config["banks"]["intervention"]["window_margin_ppm"]
        wlo, whi = float(np.min(sig["positions"])) - margin, float(np.max(sig["positions"])) + margin
        changed, kept = [], []
        for other in P["comps"][hmdb]["signals"]:
            if other["signal_index"] == sig["signal_index"]:
                continue
            if np.max(other["positions"]) < wlo or np.min(other["positions"]) > whi:
                change["signal_scale"][(hmdb, other["signal_index"])] = factor
                changed.append(int(other["signal_index"]))
            else:
                kept.append(int(other["signal_index"]))
        detail.update({"sibling_factor": factor, "target_window_ppm": [wlo, whi], "siblings_changed": changed,
                       "siblings_inside_window_kept": kept})
    elif kind in ("amount_x0.5", "amount_x2"):
        change["amount_factor"][hmdb] = 0.5 if kind == "amount_x0.5" else 2.0
    elif kind == "copy_in_place":
        change["removed"].add(hmdb)
        change["decoys"].append(make_decoy(ctx, P, key, "copy", centre, h_t, rng, spec["bank"], kind,
                                           {"rule": "exact copy of the target signal (lines, width, phase, amount)"}))
    elif kind == "decoy_at_prior":
        change["removed"].add(hmdb)
        c = ctx.prior_centre[key] + float(rng.uniform(-0.2, 0.2)) * positions.MPPM
        change["decoys"].append(make_decoy(ctx, P, key, "variant", c, h_t, rng, spec["bank"], kind,
                                           {"rule": "prior centre + U(-0.2, 0.2) mppm; parent target clean maximum",
                                            "distance_to_prior_ppm": c - ctx.prior_centre[key]}))
    elif kind == "target_at_prior":
        target = ctx.prior_centre[key] + float(rng.uniform(-0.2, 0.2)) * positions.MPPM
        change["move"][hmdb] = target - centre
        detail.update({"move_ppm": target - centre, "moved_centre_ppm": target,
                       "distance_to_prior_ppm": target - ctx.prior_centre[key]})
    else:
        raise ValueError(kind)
    change["detail"] = detail
    return change


# ---- one record ---------------------------------------------------------------------------------------

def t1_signal(sig: dict, positions_ppm, amp_scale: float, ph, P: dict, hmdb: str) -> dict:
    n = len(positions_ppm)
    key = f"{hmdb}__sig{int(sig['signal_index'])}"
    return {
        "signal_index": int(sig["signal_index"]), "amplitude_rule": "legacy_weight",
        "positions": [float(p) for p in positions_ppm], "heights": [float(w) for w in sig["weights"]],
        "multiplet_subpeak_balance_factors": [], "peak_height_normalization": 1.0, "intensity": 1.0,
        "manual_signal_scale_factor": float(amp_scale), "sigma": float(sig["width"]["sigma"]),
        "gamma": float(sig["width"]["gamma"]),
        "phase_applied": bool(ph[0]), "phase0_deg": float(ph[1]), "phase1_deg": float(ph[2]),
        "phase_pivot_ppm": P["pivot"], "global_phase0_deg": P["g0"], "global_phase1_deg": P["g1"],
        "global_phase_pivot_ppm": P["pivot"],
        "multiplet_artifact_applied": False, "multiplet_subpeak_flip_applied": False,
        "multiplet_ripple_applied": False, "multiplet_phase0_deg": 0.0, "multiplet_phase1_deg": 0.0,
        "multiplet_subpeak_flip_indices": [], "multiplet_subpeak_flip_phase0_deg": 0.0,
        "subpeak_phase0_deg": [0.0] * n, "subpeak_shifts_ppm": [], "multiplet_ripple_amp": 0.0,
        "multiplet_ripple_freq": 0.0, "multiplet_ripple_width": 0.0, "multiplet_ripple_phase_deg": 0.0,
        "label": sig.get("label", ""), "status": sig.get("status"),
        "width_level": sig["width"].get("level"), "lorentz_increment_hz": sig["width"].get("delta_hz"),
        "target_key": key if key in library.TARGET_KEYS else None,
    }


def build_record(ctx: Context, P: dict, spec: dict | None, spectrum_id: int, cal_split: str | None,
                 fit_tsp=None) -> dict:
    cfg, x, u = ctx.config, ctx.axis, P["u"]
    change = apply_change(ctx, P, spec)
    fin = P["tsp_profile"].copy()
    amounts, scales, moved_pos = {}, {}, {}
    for hmdb, comp in P["comps"].items():
        amount = 0.0 if hmdb in change["removed"] else comp["amount"] * change["amount_factor"].get(hmdb, 1.0)
        amounts[hmdb] = amount
        move = change["move"].get(hmdb, 0.0)
        for sig in comp["signals"]:
            sc = change["signal_scale"].get((hmdb, sig["signal_index"]), 1.0)
            scales[(hmdb, sig["signal_index"])] = sc
            if move:
                pos = np.asarray(sig["positions"]) + move
                moved_pos[(hmdb, sig["signal_index"])] = pos
                prof = signal_profile(x, pos + u, sig["weights"] * sig["multiplier"], sig["width"], sig["phase"], P["pivot"])
            else:
                prof = sig["profile"]
            if amount and sc:
                fin += amount * sc * prof
    for d in change["decoys"]:
        fin += d["amount"] * d["profile"]
    signal = render.phase(fin, x, P["g0"], P["g1"], P["pivot"])
    intensity = signal + P["water"] + P["noise"]

    used, endpoints = [], {}
    for hmdb, comp in sorted(P["comps"].items()):
        entry = comp["entry"]
        sigs_meta = []
        for sig in comp["signals"]:
            pos = moved_pos.get((hmdb, sig["signal_index"]), np.asarray(sig["positions"]))
            sc = scales[(hmdb, sig["signal_index"])]
            meta = t1_signal(sig, pos, sig["multiplier"] * sc, sig["phase"], P, hmdb)
            meta.update({"proportion_multiplier": sig["multiplier"], "intervention_signal_scale": sc,
                         "position_param": sig.get("position_param")})
            sigs_meta.append(meta)
            key = f"{hmdb}__sig{sig['signal_index']}"
            if key in library.TARGET_KEYS:
                amp = sig["weights"] * sig["multiplier"] * sc * amounts[hmdb]
                clean, at = render.clean_maximum(pos, amp, sig["width"]["sigma"], sig["width"]["gamma"])
                endpoints[key] = {"clean_max": clean, "clean_max_ppm": at, "over_rop_clean": clean / P["rop_clean"],
                                  "centre_ppm": float(np.average(pos, weights=sig["weights"])),
                                  "prior_centre_ppm": ctx.prior_centre[key]}
        state = comp["state"]
        if hmdb in change["removed"]:
            state = "absent"
        used.append({
            "hmdb_id": hmdb, "name": entry["name"], "concentration": float(amounts[hmdb]), "signals": sigs_meta,
            "g1_state": state, "parent_state": comp["state"], "panel": bool(entry["panel"]),
            "library_status": entry["status"],
            "component_role": "target_metabolite" if entry["panel"] else "interferent",
            "anchor_height_target": float(comp["target_height"]), "anchor_signal_index": int(comp["anchor_signal"]),
            "anchor_unit_clean_max": float(comp["anchor_unit_max"]), "amount_positive": float(comp["amount_positive"]),
            "manual_scale_applied": None, "origin": P["origin"][hmdb], "snr_positive_target": comp.get("snr_positive"),
            "trace_snr_target": P["states"].get(hmdb, {}).get("snr_target"), "unit_snr_max": comp.get("unit_snr_max"),
            "removed_by_derivation": hmdb in change["removed"],
            "intervention_amount_factor": change["amount_factor"].get(hmdb, 1.0),
            "position_move_ppm": change["move"].get(hmdb, 0.0),
            "legacy_translation_ppm": P["legacy_t"].get(hmdb),
        })
    decoys = []
    for d in change["decoys"]:
        sig_like = {"signal_index": 0, "weights": d["weights"], "width": d["width"], "label": f"UNKNOWN {d['kind']}",
                    "status": "decoy"}
        meta = t1_signal(sig_like, d["positions"], 1.0, d["phase"], P, "UNKNOWN")
        meta["target_key"] = None
        decoys.append({
            "hmdb_id": f"UNKNOWN:{d['kind']}:{d['key']}", "component_id": f"UNKNOWN:{d['kind']}:{d['key']}",
            "name": "UNKNOWN" if d["kind"] != "copy" else "copy", "component_role": "decoy",
            "decoy_kind": d["info"]["construction"], "in_h": d["kind"] != "copy", "imitates": d["key"],
            "bank": d["bank"], "bank_type": d["bank_type"], "concentration": float(d["amount"]),
            "construction": d["info"], "width_factor": d["width_factor"], "placement": d["placement"],
            "clean_max": d["clean_max"], "clean_max_ppm": d["clean_max_ppm"],
            "snr": d["clean_max"] / P["sigma_noise"], "signals": [meta],
        })
    tsp_meta = t1_signal({**P["tsp_sig"], "width": P["tsp_w"]}, P["tsp_sig"]["positions"], 1.0, P["tsp_phase"], P, "TSP-d4")
    standard = {"hmdb_id": "TSP-d4", "name": "TSP-d4", "concentration": float(P["c_tsp"]), "standard": True,
                "component_role": "standard", "signals": [tsp_meta]}
    final_hash = sha256_json(sorted([(m["hmdb_id"], f"{m['concentration']:.12g}") for m in used] +
                                    [(m["component_id"], f"{m['concentration']:.12g}") for m in decoys]))
    ds, role, index = cfg["dataset_id"], P["role"], P["index"]
    kind = "parent" if spec is None else ("derivative" if spec["bank"] == "derivative" else "intervention")
    derivation = None
    if spec is not None:
        derivation = {"bank": spec["bank"], "type": spec["type"], "focal_target_key": spec["focal"],
                      "focal_hmdb": spec["focal"].split("__sig")[0], "slot": spec["slot"],
                      "focal_parent_state": P["comps"][spec["focal"].split("__sig")[0]]["state"],
                      "seed_spec": seed_spec(P["seed"], index, "bank", spec["slot"]), **change["detail"]}
        derivation["stress_test"] = bool(change["detail"].get("outside_support", False))
    pos_sources = {}
    for name in P["params"]:
        if name in ctx.model.marginals:
            pos_sources[name] = "measured:copula"
        elif name in positions.FOLLOW:
            pos_sources[name] = f"follows:{positions.FOLLOW[name]}"
        elif any(name in s["params"] for s in ctx.model.assumed.values()):
            pos_sources[name] = "assumed"
        else:
            pos_sources[name] = "constant"
    meta = {
        "contract_id": CONTRACT_ID, "spectrum_id": int(spectrum_id), "record_id": f"{ds}:{role}:{spectrum_id:06d}",
        "dataset_id": ds, "recipe_id": cfg["recipe_id"], "role": role, "record_kind": kind,
        "parent_id": f"{ds}:{role}:{index:06d}", "parent_spectrum_id": int(index), "derivation": derivation,
        "cal_split": cal_split, "amount_rule": "snr_loguniform_v1", "profile_id": None, "profile_row": None,
        "parent_composition_sha256": P["parent_hash"], "profile_table_composition_sha256": None,
        "final_composition_sha256": final_hash,
        "genealogy_status": "new_independent_draw_no_profile" if spec is None else f"derived_from_parent:{spec['type']}",
        "water_source": P["background_source"], "background_series": P["series"], "row_source": P["row_source"],
        "row_tsp_class": P["row"]["tsp_class"], "row_provisional": bool(P["row"]["provisional"]),
        "position_sources": pos_sources,
        "positions": {"params": P["params"], "copula": P["pos_meta"]["copula"],
                      "measured": P["pos_meta"]["measured"],
                      "assumed_translation_ppm": P["pos_meta"]["assumed_translation_ppm"]},
        "reference_increment_hz": P["ref_inc"], "reference_increment_terms": P["ref_used"],
        "use_nh_amplitude": False, "reference_scale_factor": 1.0, "reference_shift": u,
        "metabolites_used": used, "decoys_used": decoys, "standard_used": standard, "states": P["states"],
        "phase": {"tier": P["tier"], "global_phase0_deg": P["g0"], "global_phase1_deg": P["g1"],
                  "pivot_ppm_generation_frame": P["pivot"]},
        "rop_clean": P["rop_clean"], "rop_clean_ppm_generation": P["rop_at"],
        "noise": {**P["nmeta"], "r": float(P["row"]["r"]), "r_rule": P["row"]["r_rule"], "rop_clean": P["rop_clean"],
                  "td_complex": noise.TD_COMPLEX, "si": noise.SI, "zf_factor": noise.SI // noise.TD_COMPLEX,
                  "lb_hz": noise.LB_HZ, "sw_hz": noise.SW_HZ, "seed_spec": seed_spec(P["seed"], index, "noise"),
                  "shared_with_parent": spec is not None},
        "water": {**P["wmeta"], "library_entry": P["entry_bg"]["id"], "source": P["background_source"],
                  "level_from": "pre-state spectrum of the parent (D12)", "shared_with_parent": spec is not None},
        "endpoints": endpoints, "seed": int(P["seed"]),
        "streams": {k: seed_spec(P["seed"], index, k) for k in STREAMS if k != "bank"},
        "versions": ctx.versions,
    }
    if fit_tsp is not None:
        try:
            ref = fit_tsp(P["x_saved"], intensity)
            meta["rop_fit"] = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in ref.to_dict().items()}
            meta["b8"] = b8_policy(ref)
        except Exception as error:      # recorded, never retried silently
            meta["rop_fit"] = {"status": "failed", "message": f"{type(error).__name__}: {error}"}
            meta["b8"] = {"valid": False, "reasons": ["fit_failed"], "eligible": False,
                          "eligible_reasons": ["fit_failed"], "warnings": [], "policy_version": B8_POLICY}
    return {"ppm": P["x_saved"], "intensity": intensity, "water": P["water"], "noise": P["noise"], "metadata": meta}


def rebuild_background(ctx: Context, meta: dict, ppm: np.ndarray) -> np.ndarray:
    return rebuild_water(ppm, ctx.bg[meta["water"]["source"]], meta["water"])

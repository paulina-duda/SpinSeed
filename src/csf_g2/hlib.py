"""Hypothesis library H of CSF-G2: every component the generator can place on the axis.

H is closed: the panel metabolites, every other metabolite of the four CSF panels the
composition can include, the TSP standard and the distinguishable UNKNOWN decoys of the
banks. Exact copies of a target (the impersonation layer of the intervention bank) are not
in H. For every signal H gives its line pattern, the rule and support of its position, the
width rule and the phase recipe, so a consumer can rebuild any realisation and decide which
components reach a window. The export is canonical JSON with a content hash.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from csf_g1 import evidence, library, render, spin
from csf_g2 import CONTRACT_ID, RECIPE_ID, positions, unknown

H_ID = "csf-g2-h-v1"
F_TARGET = set(library.TARGET_KEYS)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=float).encode()


def _pattern(entry: dict, sig: dict, lib: dict) -> dict:
    pat = sig["pattern"]
    if pat == "first_order":
        return {"type": "first_order", "n_partners": sig["partners"], "j_hz": sig["j_hz"],
                "offsets_ppm": sig["offsets_ppm"], "unit_weights": sig["unit_weights"], "protons": sig["protons"],
                "lines": "centre + offsets; weights = unit_weights x protons"}
    if pat == "fixed_offsets":
        return {"type": "fixed_offsets", "offsets_ppm": sig["offsets_ppm"], "unit_weights": sig["unit_weights"],
                "protons": sig["protons"], "lines": "centre + offsets; weights = unit_weights x protons"}
    if pat in ("ab_upper", "ab_lower"):
        return {"type": "ab_half", "half": "upper" if pat == "ab_upper" else "lower", "j_hz": entry["ab"]["j_hz"],
                "params": ["citrate_nu0", "citrate_d_hz"], "protons": sig["protons"],
                "lines": "outer = nu0 +- (D + J)/2/F, inner = nu0 +- (D - J)/2/F (Hz to ppm by F); weights "
                         "(1 - J/D) outer, (1 + J/D) inner, each half summing to 2 (two equivalent CH2)"}
    if pat == "absolute":
        return {"type": "absolute", "positions_ppm_at_zero_translation": sig["positions"], "weights": sig["weights"],
                "protons": sig.get("protons"), "lines": "positions + translation; weights as given"}
    if pat == "legacy":
        return {"type": "legacy", "positions_ppm": sig["positions"], "weights": sig["weights"],
                "recentred_to_param": sig.get("position_param"),
                "lines": "positions recentred on the parameter when one is named, else positions + metabolite "
                         "translation; weights as given (legacy intensity x heights)"}
    raise ValueError(pat)


def _param_range(model: positions.PositionModel, param: str) -> tuple[float, float, str]:
    """Support of a parameter relative to its prior value, and its provenance."""
    if param in model.marginals:
        m = model.marginals[param]
        return m.a - m.c, m.b - m.c, "measured"
    if param in positions.FOLLOW:
        m = model.marginals[positions.FOLLOW[param]]
        return m.a - m.c, m.b - m.c, f"follows {positions.FOLLOW[param]}"
    for hmdb, spec in model.assumed.items():
        if param in spec["params"]:
            return -spec["half_width_ppm"], spec["half_width_ppm"], "assumed"
    if param == "tsp_centre":
        return 0.0, 0.0, "reference"
    raise KeyError(param)


def _widths(rows: dict, pool: dict, delta_key, f_mhz: float) -> dict:
    sig, gam = [], []
    for row in rows.values():
        ref_inc, _ = evidence.reference_increment(row, pool["delta_class_median_hz"])
        w = render.width(row, delta_key, pool, ref_inc, f_mhz)
        sig.append(w["sigma"]); gam.append(w["gamma"])
    return {"sigma_ppm": [float(min(sig)), float(np.median(sig)), float(max(sig))],
            "gamma_ppm": [float(min(gam)), float(np.median(gam)), float(max(gam))]}


def signal_entries(entry: dict, model: positions.PositionModel, lib: dict, rows: dict) -> list[dict]:
    params0, legacy0 = model.centre()
    sigs0 = positions.realize(entry, params0, lib, legacy0)
    f_mhz = lib["f_mhz"]
    out = []
    for s, r in zip(entry["signals"], sigs0):
        hmdb = entry["hmdb_id"]
        key = f"{hmdb}__sig{s['signal_index']}"
        pos0, w0 = np.asarray(r["positions"]), np.asarray(r["weights"])
        centre0 = float(np.average(pos0, weights=w0)) if w0.sum() > 0 else float(np.mean(pos0))
        if s["pattern"] in ("ab_upper", "ab_lower"):
            ext = []
            for p in ("citrate_nu0", "citrate_d_hz"):
                lo, hi, _ = _param_range(model, p)
                ext.append((params0[p] + lo, params0[p] + hi))
            lines, cents = [], []
            for nu0 in ext[0]:
                for d in ext[1]:
                    p4, w4, half = spin.ab_quartet(nu0, d, entry["ab"]["j_hz"], f_mhz)
                    keep = half == (1 if s["pattern"] == "ab_upper" else -1)
                    lines.extend(p4[keep]); cents.append(float(np.average(p4[keep], weights=w4[keep])))
            reach, crange = [float(min(lines)), float(max(lines))], [float(min(cents)), float(max(cents))]
            rule = {"params": ["citrate_nu0", "citrate_d_hz"], "provenance": "measured", "dependence": "copula"}
        else:
            param = s.get("position_param")
            if param:
                lo, hi, prov = _param_range(model, param)
            elif hmdb in model.legacy_ids:
                lo, hi, prov, param = (-positions.LEGACY_UNCERTAINTY_MPPM * positions.MPPM,
                                       positions.LEGACY_UNCERTAINTY_MPPM * positions.MPPM, "assumed", f"translation:{hmdb}")
            else:
                raise KeyError(f"{key} has no position rule")
            reach = [float(pos0.min() + lo), float(pos0.max() + hi)]
            crange = [centre0 + lo, centre0 + hi]
            dep = ("copula" if prov == "measured" else "with measured sibling" if prov.startswith("follows")
                   else "one translation per metabolite" if prov == "assumed" else "fixed")
            rule = {"params": [param], "provenance": prov, "dependence": dep}
        width = _widths(rows, lib["pool"], s.get("delta_key"), f_mhz)
        sig_med, gam_med = width["sigma_ppm"][1], width["gamma_ppm"][1]
        cm, cm_at = render.clean_maximum(pos0, w0, sig_med, gam_med)
        out.append({
            "signal_index": int(s["signal_index"]), "label": s.get("label", ""), "status": s["status"],
            "target_key": key if key in F_TARGET else None, "pattern": _pattern(entry, s, lib),
            "position": {**rule, "prior_lines_ppm": [float(x) for x in pos0], "prior_weights": [float(x) for x in w0],
                         "prior_centre_ppm": centre0, "prior_clean_max_ppm_median_width": float(cm_at),
                         "centre_support_ppm": [float(c) for c in crange], "reachable_lines_ppm": reach},
            "width": {"delta_key": s.get("delta_key"), "rule": "sigma = TSP sigma of the record's row; gamma = "
                      "gamma_TSP + increment/(2F), increment: row (L1), class median (L2) or row reference set (L3)",
                      **width},
        })
    return out


def build(lib: dict, model: positions.PositionModel, rows: dict, universe: list[dict], cfg: dict) -> dict:
    components = []
    tsp = lib["entries"]["TSP-d4"]
    components.append({"component_id": "TSP-d4", "kind": "standard", "name": "TSP-d4", "panel": False,
                       "library_status": tsp["status"], "signals": signal_entries(tsp, model, lib, rows)})
    for item in universe:
        entry = lib["entries"][item["hmdb_id"]]
        components.append({
            "component_id": item["hmdb_id"], "kind": "metabolite", "name": entry["name"], "panel": bool(entry["panel"]),
            "panel_tier": item["tier"], "presence_prob": item["presence"], "library_status": entry["status"],
            "model": entry["model"], "signals": signal_entries(entry, model, lib, rows),
        })
    targets = {}
    for comp in components:
        for s in comp["signals"]:
            if s["target_key"]:
                targets[s["target_key"]] = s
    h = {
        "h_id": H_ID, "recipe_id": RECIPE_ID, "contract_id": CONTRACT_ID,
        "frame": {"reference": "TSP = 0 ppm (record axis = generation axis minus reference_shift)",
                  "f_mhz": lib["f_mhz"], "axis": cfg["axis"], "line_shape": "area-normalised Voigt per line "
                  "(sigma, gamma in ppm); a signal's lines share sigma and gamma"},
        "library": {"library_id": lib["library_id"], "content_sha256": lib["content_sha256"]},
        "positions": model.describe(),
        "phase_recipe": {**cfg["phase"], "rule": "record tier drawn once; each signal (and each decoy) gets its own "
                         "phase with the tier's signal_phase_chance; phi1 per full axis span; pivot 0 ppm in the "
                         "generation frame; global phase applied to the sum"},
        "composition": {"universe": "every metabolite of the four CSF panels in the library", "presence": cfg["amounts"]["presence"],
                        "targets_always_drawn": sorted(library.PANEL_METABOLITES), "states": cfg["states"]},
        "components": components,
        "unknown": unknown.h_rules(targets, lib["f_mhz"]),
        "not_in_h": {"exact_copies": "copy of a target signal's local shape (intervention bank, impersonation "
                                     "layer); evaluation only, never in the labeller or training"},
    }
    h["content_sha256"] = hashlib.sha256(canonical(h)).hexdigest()
    return h

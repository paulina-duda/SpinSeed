"""CSF-G1 spectral library, version r1.

What every entry holds and where it comes from (status per entry and per signal):
- validated: the representation is fixed by physics and the parameters are measured
  locally (lactate, acetate, the citrate AB quartet, creatine/creatinine CH3);
- assumed: an explicit assumption with its source (GISSMO spin systems shifted to the
  TSP scale, legacy positions of unmeasured singlets, proton counts of the panel);
- unresolved: legacy SpinBase lines and weights kept unaudited, never silently dropped.

Areas follow the protons of each group for the ten panel metabolites, glucose and TSP:
the lines of a group carry weights summing to its proton count, so with the
area-normalised Voigt of the generator an amount A gives the group the area A x protons.
Simple multiplets are first order (lactate, alanine, J from local fits or GISSMO), the
citrate AB quartet is analytic, taurine, myo-inositol and both glucose anomers come from
their GISSMO Hamiltonians. Strongly coupled systems move as rigid wholes (D3), so their
transition map to the 17 targets is computed once here and frozen.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from csf_g1 import evidence, spin

LIBRARY_ID = "csf-g1-library-r1"
REPO = Path(__file__).resolve().parents[2]
LEGACY_SPINBASE = REPO / "data/spinbase/spinbase_hmdb_csf_detected_1h.json"
LEGACY_SPINBASE_GENERAL = REPO / "data/spinbase/spinbase_1h.json"
CSF_LIST = REPO / "data/metabolites_lists/csf_list.tsv"
MANUAL_POSITIONS = [REPO / "data/metabolites_lists/csf_signal_manual_positions.tsv",
                    REPO / "data/metabolites_lists/csf_signal_manual_positions_high.tsv"]
PANELS = {name: REPO / f"data/metabolites_lists/csf_panel_{suffix}.tsv" for name, suffix in
          (("core", "core"), ("high", "high_confidence"), ("medium", "medium_confidence"), ("optional", "optional"))}
GISSMO_URLS = {e: f"https://gissmo.bmrb.io/entry/{e}/simulation_1/spin_simulation.xml"
               for e in ("bmse000120", "bmse000103", "bmse000015", "bmse000028", "bmse000979")}
MERGE_HZ = 1e-6
MIN_RELATIVE = 1e-5

PANEL_METABOLITES = {
    "HMDB0000190": "L-Lactic acid", "HMDB0000161": "L-Alanine", "HMDB0000094": "Citric acid",
    "HMDB0000042": "Acetic acid", "HMDB0000064": "Creatine", "HMDB0000562": "Creatinine",
    "HMDB0000097": "Choline", "HMDB0000123": "Glycine", "HMDB0000251": "Taurine", "HMDB0000211": "myo-Inositol",
}
TARGET_KEYS = [
    "HMDB0000190__sig0", "HMDB0000190__sig1", "HMDB0000161__sig0", "HMDB0000161__sig1",
    "HMDB0000094__sig0", "HMDB0000094__sig1", "HMDB0000042__sig0", "HMDB0000064__sig0",
    "HMDB0000064__sig1", "HMDB0000562__sig0", "HMDB0000562__sig1", "HMDB0000097__sig0",
    "HMDB0000123__sig0", "HMDB0000251__sig0", "HMDB0000251__sig1", "HMDB0000211__sig1",
    "HMDB0000211__sig2",
]
# Anchor signal of each panel metabolite, matching the anchor column of the profile table.
PANEL_ANCHOR_SIGNAL = {"HMDB0000190": 1, "HMDB0000161": 0, "HMDB0000094": 1, "HMDB0000042": 0,
                       "HMDB0000064": 1, "HMDB0000562": 0, "HMDB0000097": 0, "HMDB0000123": 0,
                       "HMDB0000251": 0, "HMDB0000211": 2}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


# ---- legacy library ---------------------------------------------------------------

def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def legacy_library() -> dict[str, dict]:
    """The merged SpinBase the csf_c1-c3 generator used (CSF entries override the general ones)."""
    primary, general = _read_json(LEGACY_SPINBASE), _read_json(LEGACY_SPINBASE_GENERAL)
    merged = {str(m["hmdb_id"]).strip().upper(): m for m in general.get("metabolites", []) if m.get("hmdb_id")}
    merged.update({str(m["hmdb_id"]).strip().upper(): m for m in primary.get("metabolites", []) if m.get("hmdb_id")})
    standards = {s["alias"]: s for s in primary.get("standards", [])}
    return {"metabolites": merged, "standards": standards}


def _manual_positions() -> dict[tuple[str, int], float]:
    out = {}
    for path in MANUAL_POSITIONS:
        frame = pd.read_csv(path, sep="\t")
        for _, row in frame.iterrows():
            target = row.get("manual_center_ppm")
            if pd.notna(target):
                out[(str(row["hmdb_id"]).strip().upper(), int(row["signal_index"]))] = float(target)
    return out


def _metabolite_shifts() -> dict[str, float]:
    frame = pd.read_csv(CSF_LIST, sep="\t")
    out = {}
    for _, row in frame.iterrows():
        for hmdb in str(row["hmdb_id"]).split(";"):
            hmdb = hmdb.strip().upper()
            if hmdb and pd.notna(row.get("shift_ppm")):
                out[hmdb] = float(row["shift_ppm"])
    return out


def panel_rows() -> dict[str, list[dict]]:
    out = {}
    for name, path in PANELS.items():
        frame = pd.read_csv(path, sep="\t")
        out[name] = [{k: (None if pd.isna(v) else v) for k, v in row.items()} for _, row in frame.iterrows()]
    return out


def _signal_reference_ppm(sig: dict) -> float | None:
    positions = [float(p) for p in sig.get("positions") or []]
    if len(positions) == 1:
        return positions[0]
    if sig.get("center") is not None:
        return float(sig["center"])
    return float(np.mean(positions)) if positions else None


def legacy_effective_signals(hmdb: str, legacy: dict, manual: dict, shifts: dict) -> list[dict]:
    """Legacy positions as csf_c1-c3 placed them before their random shift (TSP = 0)."""
    entry = legacy["metabolites"][hmdb]
    out = []
    for idx, sig in enumerate(entry.get("signals") or []):
        positions = [float(p) for p in sig.get("positions") or []]
        heights = [float(h) for h in sig.get("heights") or []]
        if not positions or len(positions) != len(heights):
            raise ValueError(f"{hmdb} sig{idx}: inconsistent legacy positions/heights")
        ref = _signal_reference_ppm(sig)
        if (hmdb, idx) in manual and ref is not None:
            move, rule = manual[(hmdb, idx)] - ref, "manual_center_ppm"
        else:
            move, rule = shifts.get(hmdb, 0.0), "metabolite_shift_ppm"
        out.append({"signal_index": idx, "positions": [p + move for p in positions], "heights": heights,
                    "intensity": float(sig.get("intensity", 1.0)), "nH_hmdb": sig.get("nH"),
                    "shift_rule": rule, "shift_ppm": move})
    return out


# ---- GISSMO systems -------------------------------------------------------------------

def gissmo_matrix(systems: dict, entry: str, label: str) -> dict:
    match = [m for m in systems[entry]["matrices"] if m["label"] == label]
    if len(match) != 1:
        raise ValueError(f"{entry}: no unique matrix {label}")
    m = match[0]
    idx = sorted(m["shifts_ppm"], key=int)
    pos = {i: k for k, i in enumerate(idx)}
    return {"names": [m["names"][i] for i in idx], "shifts": [float(m["shifts_ppm"][i]) for i in idx],
            "couplings": {(pos[a], pos[b]): float(v) for a, b, v in m["J_hz"]}, "lw_hz": m["lw_hz"]}


def _groups_by_shift(shifts: list[float], tolerance: float = 0.002) -> list[list[int]]:
    order = np.argsort(shifts)
    groups: list[list[int]] = []
    for k in order:
        if groups and abs(shifts[k] - shifts[groups[-1][0]]) < tolerance:
            groups[-1].append(int(k))
        else:
            groups.append([int(k)])
    return groups


def system_signals(matrix: dict, offset_ppm: float, f_mhz: float, weight: float = 1.0,
                   coupling_override: dict | None = None) -> tuple[list[dict], dict]:
    """Signals (one per group of equal shift) of a rigid spin system on the TSP scale."""
    couplings = dict(matrix["couplings"])
    for key, value in (coupling_override or {}).items():
        if key not in couplings and (key[1], key[0]) not in couplings:
            raise KeyError(f"coupling {key} not in the matrix")
        couplings[key if key in couplings else (key[1], key[0])] = value
    shifts = [s + offset_ppm for s in matrix["shifts"]]
    groups = _groups_by_shift(shifts)
    full = spin.hamiltonian_lines(shifts, couplings, f_mhz, groups, merge_hz=MERGE_HZ, min_relative=0.0)
    lines = spin.hamiltonian_lines(shifts, couplings, f_mhz, groups, merge_hz=MERGE_HZ, min_relative=MIN_RELATIVE)
    signals = []
    for g, members in enumerate(groups):
        sel = lines["group"] == g
        ppm, inten, share = lines["ppm"][sel], lines["intensity"][sel], lines["share"][sel, g]
        target_area = full["group_area"][g]
        inten = inten * target_area / inten.sum()            # restore the area lost by pruning
        signals.append({
            "spins": [matrix["names"][k] for k in members], "protons": len(members) * weight,
            "group_shift_ppm": float(np.mean([shifts[k] for k in members])),
            "positions": ppm.tolist(), "weights": (inten * weight).tolist(),
            "area_assigned_over_protons": float(target_area / len(members)),
            "min_share": float(share.min()), "mixed_intensity_fraction": float(inten[share < 0.9].sum() / inten.sum()),
        })
    info = {"lines_full": int(full["ppm"].size), "lines_kept": int(lines["ppm"].size),
            "dropped_intensity": float(lines["dropped_intensity"]), "merge_hz": MERGE_HZ,
            "min_relative": MIN_RELATIVE, "couplings_hz": {f"{a}-{b}": v for (a, b), v in couplings.items()},
            "shifts_tsp_ppm": shifts, "spin_names": matrix["names"]}
    return signals, info


# ---- the library -------------------------------------------------------------------

def _first_order_signal(protons: float, partners: int, j_hz: float, f_mhz: float) -> dict:
    off, w = spin.first_order_multiplet(partners, j_hz, f_mhz)
    return {"pattern": "first_order", "offsets_ppm": off.tolist(), "unit_weights": w.tolist(), "protons": protons,
            "partners": partners, "j_hz": j_hz}


def build(gissmo_systems: dict, f_mhz: float) -> dict:
    rows = evidence.source_rows()
    pool = evidence.pool_statistics(rows)
    offset = pool["dss_to_tsp_offset_ppm"]["value"]
    legacy = legacy_library()
    manual, shifts = _manual_positions(), _metabolite_shifts()
    centre = pool["centre_median_ppm"]
    jl = pool["j_hz"]["lactate"]["value"]
    ja = gissmo_matrix(gissmo_systems, "bmse000028", "merged")["couplings"][(0, 3)]
    jc = pool["j_hz"]["citrate_geminal"]["value"]
    jg = pool["j_hz"]["glucose_alpha_h1h2"]["value"]
    ala = gissmo_matrix(gissmo_systems, "bmse000028", "merged")
    entries: dict[str, dict] = {}

    def legacy_pos(hmdb, idx):
        return legacy_effective_signals(hmdb, legacy, manual, shifts)[idx]["positions"]

    # TSP: the main line carries the fit_tsp shape; 13C satellites kept from the legacy entry.
    tsp_legacy = legacy["standards"]["TSP-d4"]["signals"][0]
    entries["TSP-d4"] = {
        "hmdb_id": "TSP-d4", "name": "TSP-d4", "status": "assumed", "model": "tsp", "panel": False,
        "signals": [{"signal_index": 0, "label": "Si(CH3)3", "protons": 9.0, "status": "assumed",
                     "pattern": "fixed_offsets", "offsets_ppm": [float(p) for p in tsp_legacy["positions"]],
                     # the satellites take their share from the main line: weights sum to one per proton
                     "unit_weights": (np.asarray(tsp_legacy["heights"], dtype=float) / np.sum(tsp_legacy["heights"])).tolist(),
                     "position_param": "tsp_centre",
                     "delta_key": "tsp", "note": "main line plus legacy 13C satellites at +-0.12 ppm; 29Si satellites "
                     "are not added because the fit_tsp shape already absorbs them (D2a)"}],
        "provenance": {"shape": "fit_tsp sigma/gamma of the record's row (D2a)", "satellites": "legacy SpinBase TSP-d4"},
    }
    # Lactate: A3X first order, J from local doublet spacings, centres measured per row.
    entries["HMDB0000190"] = {
        "hmdb_id": "HMDB0000190", "name": "L-Lactic acid", "status": "validated", "model": "first_order", "panel": True,
        "signals": [
            {"signal_index": 0, "label": "CH3 d", "status": "validated", **_first_order_signal(3.0, 1, jl, f_mhz),
             "position_param": "lactate_d", "delta_key": "lactate_d"},
            {"signal_index": 1, "label": "CH q", "status": "validated", **_first_order_signal(1.0, 3, jl, f_mhz),
             "position_param": "lactate_q", "delta_key": "lactate_q"}],
        "proportion_cv_ratio": 0.05,
        "provenance": {"j_hz": pool["j_hz"]["lactate"], "areas": "protons 3:1 (fitted areas 3.000, CV 4%, n=14)"},
    }
    entries["HMDB0000161"] = {
        "hmdb_id": "HMDB0000161", "name": "L-Alanine", "status": "assumed", "model": "first_order", "panel": True,
        "signals": [
            {"signal_index": 0, "label": "CH3 d", "status": "assumed", **_first_order_signal(3.0, 1, ja, f_mhz),
             "position_param": "alanine_d", "delta_key": "alanine_d"},
            {"signal_index": 1, "label": "CH q", "status": "assumed", **_first_order_signal(1.0, 3, ja, f_mhz),
             "position_param": "alanine_q", "delta_key": None}],
        "proportion_cv_ratio": 0.10,
        "provenance": {"j_hz": {"value": ja, "source": GISSMO_URLS["bmse000028"]},
                       "alanine_q_ppm": {"value": ala["shifts"][3] + offset, "source": "GISSMO + DSS-to-TSP offset"},
                       "alanine_d_constant_ppm": {"value": ala["shifts"][0] + offset,
                                                  "source": "GISSMO + offset; measured centre used in its one row"}},
    }
    entries["HMDB0000094"] = {
        "hmdb_id": "HMDB0000094", "name": "Citric acid", "status": "validated", "model": "ab", "panel": True,
        "signals": [{"signal_index": 0, "label": "AB upper half", "protons": 2.0, "status": "validated",
                     "pattern": "ab_upper", "delta_key": "citrate_hi"},
                    {"signal_index": 1, "label": "AB lower half", "protons": 2.0, "status": "validated",
                     "pattern": "ab_lower", "delta_key": "citrate_lo"}],
        "ab": {"j_hz": jc, "position_params": ["citrate_nu0", "citrate_d_hz"]},
        "proportion_cv_ratio": None,
        "provenance": {"j_hz": pool["j_hz"]["citrate_geminal"], "model": "AB quartet of two equivalent CH2 groups "
                       "(Choi et al. 2013), centre and D measured per row, weights (1 -+ J/D)"},
    }

    def singlet(hmdb, name, idx, label, protons, param, delta_key, status):
        return {"signal_index": idx, "label": label, "protons": protons, "status": status, "pattern": "fixed_offsets",
                "offsets_ppm": [0.0], "unit_weights": [1.0], "position_param": param, "delta_key": delta_key}

    entries["HMDB0000042"] = {"hmdb_id": "HMDB0000042", "name": "Acetic acid", "status": "validated",
                              "model": "singlets", "panel": True,
                              "signals": [singlet("HMDB0000042", "", 0, "CH3 s", 3.0, "acetate", "acetate", "validated")],
                              "proportion_cv_ratio": None, "provenance": {"centre": "measured per row"}}
    entries["HMDB0000064"] = {"hmdb_id": "HMDB0000064", "name": "Creatine", "status": "assumed", "model": "singlets",
                              "panel": True, "signals": [
                                  singlet("HMDB0000064", "", 0, "CH2 s", 2.0, "creatine_ch2", None, "assumed"),
                                  singlet("HMDB0000064", "", 1, "CH3 s", 3.0, "creatine_ch3", "cr_crn_ch3", "validated")],
                              "proportion_cv_ratio": 0.10,
                              "provenance": {"creatine_ch2_ppm": {"value": legacy_pos("HMDB0000064", 0)[0],
                                                                  "source": "legacy manual_center_ppm (undocumented)"},
                                             "creatine_ch3": "lower of the two tallest mu of the CH3 fit, per row"}}
    entries["HMDB0000562"] = {"hmdb_id": "HMDB0000562", "name": "Creatinine", "status": "assumed", "model": "singlets",
                              "panel": True, "signals": [
                                  singlet("HMDB0000562", "", 0, "CH3 s", 3.0, "creatinine_ch3", "cr_crn_ch3", "validated"),
                                  singlet("HMDB0000562", "", 1, "CH2 s", 2.0, "creatinine_ch2", None, "assumed")],
                              "proportion_cv_ratio": 0.10,
                              "provenance": {"creatinine_ch2_ppm": {"value": legacy_pos("HMDB0000562", 1)[0],
                                                                    "source": "legacy manual_center_ppm (undocumented)"},
                                             "creatinine_ch3": "higher of the two tallest mu of the CH3 fit, per row"}}
    chol = legacy_effective_signals("HMDB0000097", legacy, manual, shifts)
    chol_signals = [singlet("HMDB0000097", "", 0, "N(CH3)3 s", 9.0, "choline_nme3", None, "assumed")]
    for idx in (1, 2):
        s = chol[idx]
        w = np.asarray(s["heights"]) / np.sum(s["heights"])
        centre_legacy = float(np.mean(s["positions"]))
        chol_signals.append({"signal_index": idx, "label": "NCH2 m" if idx == 1 else "OCH2 m", "protons": 2.0,
                             "status": "unresolved", "pattern": "fixed_offsets",
                             "offsets_ppm": (np.asarray(s["positions"]) - centre_legacy).tolist(),
                             "unit_weights": w.tolist(), "position_param": f"choline_sig{idx}", "delta_key": None,
                             "note": "legacy line pattern, proton-normalised; spin system not audited"})
    entries["HMDB0000097"] = {"hmdb_id": "HMDB0000097", "name": "Choline", "status": "assumed", "model": "singlets",
                              "panel": True, "signals": chol_signals, "proportion_cv_ratio": 0.10,
                              "provenance": {"choline_nme3_ppm": {"value": chol[0]["positions"][0],
                                                                  "source": "legacy SpinBase + csf_list shift"},
                                             "ch2_groups": "legacy lines (manual centre 4.0 ppm for OCH2 undocumented)"}}
    entries["HMDB0000123"] = {"hmdb_id": "HMDB0000123", "name": "Glycine", "status": "assumed", "model": "singlets",
                              "panel": True, "signals": [singlet("HMDB0000123", "", 0, "CH2 s", 2.0, "glycine", None,
                                                                 "assumed")],
                              "proportion_cv_ratio": None,
                              "provenance": {"glycine_ppm": {"value": legacy_pos("HMDB0000123", 0)[0],
                                                             "source": "legacy manual_center_ppm (undocumented)"}}}

    def rigid(entry_id, label, hmdb, name, signal_order, weight=1.0, override=None):
        matrix = gissmo_matrix(gissmo_systems, entry_id, label)
        signals, info = system_signals(matrix, offset, f_mhz, weight, override)
        return signals, info

    tau, tau_info = rigid("bmse000120", "merged", "HMDB0000251", "Taurine", None)
    entries["HMDB0000251"] = {
        "hmdb_id": "HMDB0000251", "name": "Taurine", "status": "assumed", "model": "spin_system", "panel": True,
        "signals": [{"signal_index": i, "label": f"CH2 {'S-side' if i == 0 else 'N-side'} (GISSMO {s['group_shift_ppm']:.4f})",
                     "status": "assumed", "pattern": "absolute", **s, "position_param": "taurine_translation",
                     "delta_key": None} for i, s in enumerate(tau)],
        "proportion_cv_ratio": None, "system": tau_info,
        "provenance": {"source": GISSMO_URLS["bmse000120"], "offset_ppm": offset, "translation": "none measured: constant"},
    }
    myo, myo_info = rigid("bmse000103", "merged", "HMDB0000211", "myo-Inositol", None)
    myo_labels = ["H5 t", "H1/H3 dd", "H4/H6 t", "H2 t"]
    entries["HMDB0000211"] = {
        "hmdb_id": "HMDB0000211", "name": "myo-Inositol", "status": "assumed", "model": "spin_system", "panel": True,
        "signals": [{"signal_index": i, "label": myo_labels[i], "status": "assumed", "pattern": "absolute", **s,
                     "position_param": "myo_translation", "delta_key": None} for i, s in enumerate(myo)],
        "proportion_cv_ratio": None, "system": myo_info,
        "provenance": {"source": GISSMO_URLS["bmse000103"], "offset_ppm": offset, "translation": "none measured: constant"},
    }
    frac = gissmo_systems["bmse000015"]["merged_h1_areas"]
    alpha_m = gissmo_matrix(gissmo_systems, "bmse000015", "sub_matrix_2")
    h1 = alpha_m["names"].index("43"); h2 = alpha_m["names"].index("42")
    alpha, alpha_info = system_signals(alpha_m, offset, f_mhz, frac["alpha_fraction"], {(h1, h2): jg})
    beta, beta_info = system_signals(gissmo_matrix(gissmo_systems, "bmse000015", "sub_matrix_1"), offset, f_mhz,
                                     1.0 - frac["alpha_fraction"])
    glc = []
    for anomer, sigs in (("alpha", alpha), ("beta", beta)):
        for s in sigs:
            is_h1 = anomer == "alpha" and "43" in s["spins"]
            glc.append({"label": f"{anomer} {'+'.join(s['spins'])} ({s['group_shift_ppm']:.4f})", "status": "assumed",
                        "pattern": "absolute", **s, "position_param": "glucose_alpha_translation" if anomer == "alpha"
                        else "glucose_beta_translation", "delta_key": "glucose_a_h1" if is_h1 else None,
                        "anomer": anomer, "alpha_h1": is_h1})
    for i, s in enumerate(glc):
        s["signal_index"] = i
    entries["HMDB0000122"] = {
        "hmdb_id": "HMDB0000122", "name": "D-Glucose", "status": "assumed", "model": "spin_system", "panel": False,
        "signals": glc, "proportion_cv_ratio": None,
        "system": {"alpha": alpha_info, "beta": beta_info, "anomer_fraction": frac},
        "provenance": {"source": GISSMO_URLS["bmse000015"], "offset_ppm": offset,
                       "j12_alpha_hz": {"value": jg, "replaces": alpha_m["couplings"].get((h2, h1), alpha_m["couplings"].get((h1, h2))),
                                        "source": "local alpha-H1 spacing (explicit calibration)"},
                       "translation": "alpha system follows the measured alpha-H1 centre of the row; beta constant"},
    }
    # Constants for every position parameter (TSP-referenced ppm; Hz for citrate_d_hz).
    constants = {
        "tsp_centre": 0.0,
        "acetate": centre["acetate"], "formate": centre["formate"], "lactate_d": centre["lactate_d"],
        "lactate_q": centre["lactate_q"], "alanine_d": ala["shifts"][0] + offset, "alanine_q": ala["shifts"][3] + offset,
        "citrate_nu0": pool["citrate_ab_median"]["nu0_ppm"], "citrate_d_hz": pool["citrate_ab_median"]["d_hz"],
        "creatine_ch3": pool["creatine_ch3_median_ppm"], "creatinine_ch3": pool["creatinine_ch3_median_ppm"],
        "creatine_ch2": legacy_pos("HMDB0000064", 0)[0], "creatinine_ch2": legacy_pos("HMDB0000562", 1)[0],
        "choline_nme3": chol[0]["positions"][0], "choline_sig1": float(np.mean(chol[1]["positions"])),
        "choline_sig2": float(np.mean(chol[2]["positions"])), "glycine": legacy_pos("HMDB0000123", 0)[0],
        "taurine_translation": 0.0, "myo_translation": 0.0, "glucose_alpha_translation": 0.0,
        "glucose_beta_translation": 0.0,
    }
    alpha_h1_centre = [s for s in glc if s["alpha_h1"]][0]
    alpha_h1_centre = float(np.average(alpha_h1_centre["positions"], weights=alpha_h1_centre["weights"]))
    constants["glucose_alpha_translation"] = centre["glucose_a_h1"] - alpha_h1_centre
    measured_keys = {"acetate": "acetate", "formate": "formate", "lactate_d": "lactate_d", "lactate_q": "lactate_q",
                     "alanine_d": "alanine_d", "creatine_ch3": "creatine_ch3_ppm", "creatinine_ch3": "creatinine_ch3_ppm",
                     "citrate": "citrate_ab", "glucose_alpha_translation": "glucose_a_h1"}
    return {
        "library_id": LIBRARY_ID, "f_mhz": f_mhz, "entries": entries, "constants": constants,
        "measured_position_keys": measured_keys, "glucose_alpha_h1_pattern_centre_ppm": alpha_h1_centre,
        "dss_to_tsp_offset_ppm": pool["dss_to_tsp_offset_ppm"], "pool": pool,
        "target_keys": TARGET_KEYS, "panel_anchor_signal": PANEL_ANCHOR_SIGNAL,
        "rules": {"merge_hz": MERGE_HZ, "min_relative": MIN_RELATIVE,
                  "proportion_multipliers": "lognormal, mean 1, ratio CV 5% for measured stable ratios (lactate), "
                                            "10% otherwise; none inside one spin system",
                  "legacy_entries": "unresolved: legacy positions/weights kept, never dropped"},
    }


def add_legacy_entries(library: dict, hmdb_ids: list[str]) -> None:
    """Every other metabolite a mixture may contain, unaudited (status unresolved)."""
    legacy = legacy_library()
    manual, shifts = _manual_positions(), _metabolite_shifts()
    for hmdb in hmdb_ids:
        if hmdb in library["entries"]:
            continue
        if hmdb not in legacy["metabolites"]:
            raise KeyError(f"{hmdb} is not in the legacy library")
        signals = []
        for s in legacy_effective_signals(hmdb, legacy, manual, shifts):
            heights = np.asarray(s["heights"], dtype=float)
            signals.append({"signal_index": s["signal_index"], "label": "legacy", "status": "unresolved",
                            "pattern": "legacy", "positions": s["positions"],
                            "weights": (heights * s["intensity"]).tolist(), "protons": None,
                            "legacy_intensity": s["intensity"], "legacy_heights": s["heights"],
                            "nH_hmdb": s["nH_hmdb"], "shift_rule": s["shift_rule"], "shift_ppm": s["shift_ppm"],
                            "delta_key": "formate" if hmdb == "HMDB0000142" else None,
                            "position_param": "formate" if hmdb == "HMDB0000142" else None})
        name = legacy["metabolites"][hmdb].get("name", "")
        library["entries"][hmdb] = {"hmdb_id": hmdb, "name": name, "status": "unresolved", "model": "legacy",
                                    "panel": False, "signals": signals, "proportion_cv_ratio": 0.10 if len(signals) > 1 else None,
                                    "provenance": {"lines": "legacy SpinBase (csf_c1-c3), legacy weights intensity x heights",
                                                   "positions": "legacy effective positions (manual centre or csf_list shift)"}}


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

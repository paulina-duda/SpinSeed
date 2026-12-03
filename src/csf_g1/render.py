"""Rendering of CSF-G1 components, written to match the T1 consumer exactly.

Lines are area-normalised Voigts (the generator's and T1's `voigt_profile`); a signal's
lines share sigma and gamma; signal and global phases are T1's Hilbert phases on the
full generation axis with phi1 per full axis span. A metabolite's observed profile is
linear in its amount, so it is rendered once per unit amount and scaled.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import hilbert
from scipy.special import wofz

from csf_g1 import evidence, spin


def voigt(x: np.ndarray, centre: float, amplitude: float, gamma: float, sigma: float) -> np.ndarray:
    z = ((x - centre) + 1j * gamma) / (sigma * np.sqrt(2))
    return amplitude * np.real(wofz(z)) / (sigma * np.sqrt(2 * np.pi))


def lines(x: np.ndarray, positions, amplitudes, gamma: float, sigma: float) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    for mu, a in zip(positions, amplitudes):
        if a != 0.0:
            out += voigt(x, float(mu), float(a), gamma, sigma)
    return out


def phase(profile: np.ndarray, x: np.ndarray, phi0: float, phi1: float, pivot: float | None) -> np.ndarray:
    """T1 `components.phase`, character for character in effect."""
    if abs(phi0) < 1e-15 and abs(phi1) < 1e-15:
        return profile.copy()
    pivot = (x[0] + x[-1]) / 2 if pivot is None else pivot
    angle = np.deg2rad(phi0 + phi1 * (x - pivot) / (x[-1] - x[0]))
    return np.real(hilbert(profile) * np.exp(1j * angle))


def clean_maximum(positions, amplitudes, sigma: float, gamma: float, lo: float | None = None,
                  hi: float | None = None) -> tuple[float, float]:
    """T1 `Signal.maximum`: 0.0001 ppm grid +-0.04 ppm around the lines, then a bounded refinement."""
    positions = np.asarray(positions, dtype=float)
    amplitudes = np.asarray(amplitudes, dtype=float)
    if not np.any(amplitudes):
        return 0.0, float(np.mean(positions))
    a, b = float(positions.min() - .04), float(positions.max() + .04)
    if lo is not None:
        a = max(a, lo)
    if hi is not None:
        b = min(b, hi)
    grid = np.linspace(a, b, int(np.ceil((b - a) / .0001)) + 1)
    values = lines(grid, positions, amplitudes, gamma, sigma)
    i = int(values.argmax())
    fit = minimize_scalar(lambda t: -float(lines(np.array([t]), positions, amplitudes, gamma, sigma)[0]),
                          bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded",
                          options={"xatol": 1e-12})
    if values[i] >= -fit.fun:
        return float(values[i]), float(grid[i])
    return -float(fit.fun), float(fit.x)


# ---- per-record geometry and widths ----------------------------------------------------

def position_params(library: dict, row: dict) -> tuple[dict, dict]:
    """Position parameters of a record: the row's measured values where it has them (D2a/D9), else constants."""
    params = dict(library["constants"])
    source = {k: "constant" for k in params}
    c = row["centre_ppm"]
    for key in ("acetate", "formate", "lactate_d", "lactate_q", "alanine_d"):
        if key in c:
            params[key], source[key] = c[key], f"row:{row['source']}"
    if row["creatine_ch3_ppm"] is not None:
        params["creatine_ch3"], source["creatine_ch3"] = row["creatine_ch3_ppm"], f"row:{row['source']}"
        params["creatinine_ch3"], source["creatinine_ch3"] = row["creatinine_ch3_ppm"], f"row:{row['source']}"
    if row["citrate_ab"]:
        params["citrate_nu0"], source["citrate_nu0"] = row["citrate_ab"]["nu0_ppm"], f"row:{row['source']}"
        params["citrate_d_hz"], source["citrate_d_hz"] = row["citrate_ab"]["d_hz"], f"row:{row['source']}"
    if "glucose_a_h1" in c:
        params["glucose_alpha_translation"] = c["glucose_a_h1"] - library["glucose_alpha_h1_pattern_centre_ppm"]
        source["glucose_alpha_translation"] = f"row:{row['source']}"
    return params, source


def realize(entry: dict, params: dict, library: dict) -> list[dict]:
    """Positions (TSP-relative ppm) and per-unit-amount line weights of every signal of an entry."""
    f_mhz = library["f_mhz"]
    out = []
    for s in entry["signals"]:
        pat = s["pattern"]
        if pat in ("first_order", "fixed_offsets"):
            centre = float(params[s["position_param"]])
            pos = centre + np.asarray(s["offsets_ppm"], dtype=float)
            w = np.asarray(s["unit_weights"], dtype=float) * float(s["protons"])
        elif pat in ("ab_upper", "ab_lower"):
            ab = entry["ab"]
            p, w4, half = spin.ab_quartet(float(params["citrate_nu0"]), float(params["citrate_d_hz"]), ab["j_hz"], f_mhz)
            keep = half == (1 if pat == "ab_upper" else -1)
            pos, w = p[keep], w4[keep] * 2.0                 # two equivalent CH2 groups: 4 protons in all
        elif pat == "absolute":
            pos = np.asarray(s["positions"], dtype=float) + float(params[s["position_param"]])
            w = np.asarray(s["weights"], dtype=float)
        elif pat == "legacy":
            pos = np.asarray(s["positions"], dtype=float)
            if s.get("position_param"):
                pos = pos - np.mean(pos) + float(params[s["position_param"]])
            w = np.asarray(s["weights"], dtype=float)
        else:
            raise ValueError(f"unknown pattern {pat}")
        out.append({"signal_index": int(s["signal_index"]), "positions": pos, "weights": w,
                    "delta_key": s.get("delta_key"), "status": s["status"], "label": s.get("label", "")})
    return out


def width(row: dict, delta_key: str | None, pool: dict, reference_increment: float, f_mhz: float) -> dict:
    """sigma and gamma of a signal: TSP sigma; gamma_TSP + increment/(2F) with the hierarchical rule."""
    sigma, gamma_tsp = float(row["tsp"]["sigma_ppm"]), float(row["tsp"]["gamma_ppm"])
    if delta_key == "tsp":
        delta, level = 0.0, "tsp"
    elif delta_key and delta_key in row["delta_hz"]:
        delta, level = float(row["delta_hz"][delta_key]), "L1_row"
    elif delta_key in evidence.CLASS_MEDIAN_SIGNALS:
        cls = "valid" if row["tsp_class"] == "valid" else "boundary"
        delta, level = float(pool["delta_class_median_hz"][cls][delta_key]), f"L2_class_{cls}"
    else:
        delta, level = float(reference_increment), "L3_row_reference"
    gamma = gamma_tsp + delta / (2.0 * f_mhz)
    return {"sigma": sigma, "gamma": gamma, "delta_hz": delta, "level": level, "admissible": bool(gamma >= 0.0)}

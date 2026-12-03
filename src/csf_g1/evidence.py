"""Measured inputs of CSF-G1, taken from saved summaries only.

`realism.json` (spinsense-ml, 2026-10-19) holds, for the 20 non-pilot spectra, the
operational TSP fit (`fit_tsp`, the Rop of T1), the noise per region and auxiliary
line fits. Only the 15 allowed sources are used here. Nothing in this module opens a
spectrum.

Rules, as decided by the owner on 2026-10-20 (docs/csf_g1_wykonanie.md):
- D2a: TSP sigma/gamma and the Lorentz increments of the metabolites come from the
  same source and the same `fit_tsp` family. A good auxiliary fit has status "ok" and
  rel_rms < 0.03 in both the free fit and the fit with sigma fixed at the TSP sigma.
- D10: r = noise SD / Rop from the upper region for CSF_B_12 and CSF_B_13, the mean
  of both regions for the other sources.
- Five sources whose TSP sigma sits at the lower bound stay in, marked provisional.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from csf_g1 import registry

REALISM = Path("/home/paulina/Documents/spinsense-ml/results/csf_g1/realism_20261019/realism.json")
SIGMA_LOWER_BOUND = 5e-5          # fit_tsp lower bound of sigma, ppm
SIGMA_BOUNDARY = SIGMA_LOWER_BOUND * 1.01
UPPER_REGION_ONLY = {"CSF_B_12", "CSF_B_13"}   # D10
GOOD_RMS = 0.03
FIT_NAMES = ("acetate", "formate", "lactate_d", "lactate_q", "alanine_d", "glucose_a_h1",
             "citrate_lo", "citrate_hi", "cr_crn_ch3", "creatine_ch2", "myo_sig2")
# Signals whose Lorentz increment has a class median (n >= 8 good fits among the valid sources).
CLASS_MEDIAN_SIGNALS = ("acetate", "formate", "lactate_d", "lactate_q", "glucose_a_h1",
                        "citrate_lo", "citrate_hi", "cr_crn_ch3")
# Reference set for signals without any measured increment (hierarchical assumption, see library).
REFERENCE_SET = ("acetate", "lactate_d", "lactate_q", "cr_crn_ch3")
# GISSMO shifts (DSS = 0) of the signals that are also measured locally; for the offset to TSP = 0.
GISSMO_MEASURED = {"lactate_d": 1.31581, "lactate_q": 4.09935, "glucose_a_h1": 5.2223}
CR_CRN_WINDOW = (3.035, 3.055)

_TAILS = ("_control_D2O_TSP_256_presat", "_norma_100ulD2O_TSP_256_presat", "_norma_presat", "_control_presat")


def short(title: str) -> str:
    for tail in _TAILS:
        title = title.replace(tail, "")
    return title


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load() -> dict[str, dict]:
    data = json.loads(REALISM.read_text())
    allowed = registry.by_id()
    out = {}
    for spectrum in data["spectra"]:
        key = short(spectrum["title"])
        if key in allowed:
            out[key] = spectrum
    missing = sorted(set(allowed) - set(out))
    if missing:
        raise ValueError(f"realism.json lacks allowed sources: {missing}")
    return out


def good(fit: dict | None) -> bool:
    return bool(fit) and fit.get("status") == "ok" and float(fit.get("rel_rms", 1.0)) < GOOD_RMS


def tsp_class(tsp: dict) -> str:
    reasons = list(tsp["reasons"])
    if tsp["valid"]:
        return "valid"
    if "width_boundary" in reasons and tsp["sigma_ppm"] <= SIGMA_BOUNDARY:
        return "sigma_boundary" if reasons == ["width_boundary"] else "sigma_boundary_plus"
    return "invalid_other"


def _cr_crn(free: dict) -> tuple[float, float] | None:
    mu, h = np.asarray(free["mu"], dtype=float), np.asarray(free["h"], dtype=float)
    inside = np.flatnonzero((mu >= CR_CRN_WINDOW[0]) & (mu <= CR_CRN_WINDOW[1]))
    if inside.size < 2:
        return None
    top = inside[np.argsort(h[inside])[::-1][:2]]
    low, high = sorted(float(m) for m in mu[top])
    return low, high


def source_rows(realism: dict | None = None) -> dict[str, dict]:
    """One parameter row per allowed source: TSP, r, increments and centres (TSP-referenced ppm)."""
    realism = realism or load()
    reg = registry.by_id()
    rows = {}
    for sid, spectrum in realism.items():
        tsp, sf = spectrum["tsp"], float(spectrum["meta"]["SF"])
        regions = {tuple(r["region"]): r for r in spectrum["noise"]}
        low, high = regions[(-0.6, -0.25)], regions[(9.4, 10.1)]
        r_low, r_high = low["sd_model"] / tsp["height"], high["sd_model"] / tsp["height"]
        rule = "upper_region" if sid in UPPER_REGION_ONLY else "mean_of_regions"
        r = r_high if rule == "upper_region" else 0.5 * (r_low + r_high)
        fits = spectrum["fits"]
        delta, centre, mu = {}, {}, {}
        for name in FIT_NAMES:
            rec = fits.get(name) or {}
            free, fixed = rec.get("free"), rec.get("tsp_sigma")
            if good(free) and good(fixed):
                delta[name] = 2.0 * float(fixed["gamma"]) * sf - float(tsp["lorentz_fwhm_hz"])
                centre[name] = float(np.mean(free["mu"]))
                mu[name] = [float(m) for m in free["mu"]]
        cit = None
        if "citrate_lo" in centre and "citrate_hi" in centre:
            cit = {"nu0_ppm": 0.5 * (centre["citrate_lo"] + centre["citrate_hi"]),
                   "d_hz": (centre["citrate_hi"] - centre["citrate_lo"]) * sf}
        crcrn = _cr_crn(fits["cr_crn_ch3"]["free"]) if "cr_crn_ch3" in centre else None
        rows[sid] = {
            "source": sid, "series": reg[sid]["series"], "role": reg[sid]["role"], "sf_mhz": sf,
            "tsp": {k: tsp[k] for k in ("height", "centre_ppm", "sigma_ppm", "gamma_ppm", "phase_deg", "valid",
                                        "reasons", "lorentz_fwhm_hz", "gauss_fwhm_hz")},
            "tsp_class": tsp_class(tsp), "provisional": tsp_class(tsp) != "valid",
            "r": r, "r_rule": rule, "r_low": r_low, "r_high": r_high,
            "noise_regions": {
                "low": {"sd_model": low["sd_model"], "acf": low["model_acf"], "psd_band": low["model_psd_band_0.04_0.06"]},
                "high": {"sd_model": high["sd_model"], "acf": high["model_acf"], "psd_band": high["model_psd_band_0.04_0.06"]},
            },
            "delta_hz": delta, "centre_ppm": centre, "mu_ppm": mu, "citrate_ab": cit,
            "creatine_ch3_ppm": crcrn[0] if crcrn else None, "creatinine_ch3_ppm": crcrn[1] if crcrn else None,
        }
    return rows


def pool_statistics(rows: dict[str, dict], realism: dict | None = None) -> dict:
    """Constants used where a row lacks a measurement, and the locally measured J values."""
    realism = realism or load()

    def med(values):
        values = [v for v in values if v is not None]
        return float(np.median(values)) if values else None

    centre = {name: med([r["centre_ppm"].get(name) for r in rows.values()]) for name in FIT_NAMES}
    counts = {name: sum(name in r["centre_ppm"] for r in rows.values()) for name in FIT_NAMES}
    class_delta = {}
    for cls in ("valid", "boundary"):
        members = [r for r in rows.values() if (r["tsp_class"] == "valid") == (cls == "valid")]
        class_delta[cls] = {name: med([r["delta_hz"].get(name) for r in members]) for name in CLASS_MEDIAN_SIGNALS}
        class_delta[cls]["n_sources"] = len(members)

    def spacings(name):
        out = []
        for sid, spectrum in realism.items():
            rec = spectrum["fits"].get(name) or {}
            if good(rec.get("free")) and good(rec.get("tsp_sigma")):
                out.extend(rec.get("spacings_hz") or [])
        return out

    lactate_j = spacings("lactate_d")
    citrate_j = spacings("citrate_lo") + spacings("citrate_hi")
    glucose_j = spacings("glucose_a_h1")
    offsets = {name: med([r["centre_ppm"].get(name) for r in rows.values()]) - g
               for name, g in GISSMO_MEASURED.items()}
    cit = [r["citrate_ab"] for r in rows.values() if r["citrate_ab"]]
    return {
        "centre_median_ppm": centre, "centre_counts": counts,
        "delta_class_median_hz": class_delta,
        "j_hz": {
            "lactate": {"value": med(lactate_j), "n": len(lactate_j), "min": min(lactate_j), "max": max(lactate_j),
                        "source": "median spacing of good lactate doublet fits, allowed pool"},
            "citrate_geminal": {"value": med(citrate_j), "n": len(citrate_j), "min": min(citrate_j),
                                "max": max(citrate_j), "source": "median spacing of good citrate lo/hi fits, both halves"},
            "glucose_alpha_h1h2": {"value": med(glucose_j), "n": len(glucose_j), "min": min(glucose_j),
                                   "max": max(glucose_j), "source": "median spacing of good glucose alpha-H1 fits"},
        },
        "dss_to_tsp_offset_ppm": {
            "value": med(list(offsets.values())), "per_signal": offsets,
            "source": "median over lactate CH3, lactate CH and glucose alpha-H1 of (local median centre - GISSMO shift)",
        },
        "citrate_ab_median": {"nu0_ppm": med([c["nu0_ppm"] for c in cit]), "d_hz": med([c["d_hz"] for c in cit]),
                              "n": len(cit)},
        "creatine_ch3_median_ppm": med([r["creatine_ch3_ppm"] for r in rows.values()]),
        "creatinine_ch3_median_ppm": med([r["creatinine_ch3_ppm"] for r in rows.values()]),
    }


def reference_increment(row: dict, class_delta: dict) -> tuple[float, list[str]]:
    """Row-level increment for signals never measured: median over the reference set of this row."""
    cls = "valid" if row["tsp_class"] == "valid" else "boundary"
    values, used = [], []
    for name in REFERENCE_SET:
        if name in row["delta_hz"]:
            values.append(row["delta_hz"][name]); used.append(f"{name}:row")
        elif class_delta[cls].get(name) is not None:
            values.append(class_delta[cls][name]); used.append(f"{name}:class_{cls}")
    return float(np.median(values)), used

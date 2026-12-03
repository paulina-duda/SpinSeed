#!/usr/bin/env python3
"""csf_c3 ground truth against its DeepPicker peaks: a fair measure and an indicator of absurd fits.

The accepted idea is in docs/csf_c3_gt_vs_deeppicker.md. A record enters exactly as it entered
DeepPicker in scripts/csf_deeppicker_batch.py: prepare() of the fit trial (axis against the
tallest TSP point, TSP = 1e6, cut 0.4-4.3 ppm) and the same arPLS baseline, recomputed with the
same function because the batch did not keep it. The peaks are the ones the batch saved. The
true lines are rebuilt from metadata as gt_components() rebuilds them, on the same axis and
scale; nothing is fitted to anything.

Lines closer than half the record's line FWHM form one group. Whether a group is measurable is
decided by how precisely an unweighted least-squares fit of the true model would find its area:
known shapes, a free amplitude and shift for every group of the cut, and the noise covariance
measured on the ground-truth residuals. (The strict Cramer-Rao bound is of no use here: half of
the simulated noise is smoothed by a 31-point box, which leaves a band of frequencies almost
free of noise.) DeepPicker peaks are paired with groups one to one within a position tolerance,
maximising the area their profiles share. The other peaks are classified by where their area
comes from, the missed groups by why they were missed. A peak's unsupported area, the part of
its profile above the true corrected spectrum, measures how absurd it is; a version without
ground truth compares the peak with the corrected data instead.

Stages, in this order, each writing into --out:
  --select       draw the sample and record it before anything is compared
  --noise        measure the noise autocorrelation on the development records
  --check        reproduction checks on the development records and on the trial's records
  --self-check   synthetic pickers with known errors; Monte Carlo test of the bound
  --measure      the full measure on the sample and on the fit trial's three records
  --screen       the absurd-fit indicator on every ok record
  --sensitivity  merge distance, tolerance and threshold varied on 200 sampled records
  --report       summary.json and report.html
Parallel stages write one part per record and resume from the missing ones.
"""
import os

# One thread per process: many processes, each starting its own BLAS threads, would only compete.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.linalg import LinAlgError, cho_factor, cho_solve  # noqa: E402
from scipy.optimize import brentq, least_squares, linear_sum_assignment  # noqa: E402
from scipy.signal import welch  # noqa: E402
from scipy.special import wofz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
for _path in ("scripts", "src", "tests"):
    sys.path.insert(0, str(ROOT / _path))
from csf_fit_trial import (PIVOT_KEYS, ROI, arpls_lambda, collect, gt_components, load_spectrum,  # noqa: E402
                           prepare, sha256, voigt_unit)
from processing.baseline_fit import arpls_baseline  # noqa: E402
from spinforge_paths import DATA_ROOT  # noqa: E402

DATASET = DATA_ROOT / "outputs/csf_c3_12500_seed42/csf_c3_12500_seed42.h5"
DEEPPICKER_DIR = DATA_ROOT / "derived/csf_c3_deeppicker_arpls_L0.1"
DEEPPICKER_H5 = DEEPPICKER_DIR / "csf_c3_deeppicker_arpls_L0.1.h5"
CUTOFF_PPM = 0.1                    # the batch's arPLS cutoff
SAMPLE_SEED, SAMPLE_SIZE = 42, 1000
DEVELOPMENT = tuple(range(20))      # the batch kept these records' tool files
TRIAL = (8182, 1115, 9673)          # the fit trial's simulations
SETTINGS = {
    "merge_fwhm": 0.5,              # lines closer than this, in record FWHM, form one group
    "tolerance_fwhm": 0.5,          # a peak may pair with a group within this, in the group's FWHM
    "measurable_snr": 5.0,          # a group's area over its least-squares standard deviation
    "pick_scale": 5.5,              # deep_picker_1d -scale: lower peaks, in tool noise, are not picked
    "stronger_ratio": 3.0,          # a neighbour this many times taller ...
    "stronger_distance_fwhm": 1.0,  # ... within this distance, in record FWHM
    "split_overlap": 0.5,           # share of an unpaired peak's area lying under a paired group
    "absorbed_cover": 0.5,          # share of a missed group covered by the excess area of paired peaks
    "absurd_fraction": 0.5,         # unsupported share of a peak's area ...
    "absurd_line_sigma": 5.0,       # ... and unsupported area at least that of a line this tall, in noise
    "free_noise_k": 2.0,            # without ground truth: tool noise allowed above the corrected data
    "area_half_window_ppm": 0.2,    # a line's area: integral over +-this about its centre, tail-corrected
    "acf_lags": 40,                 # noise autocorrelation kept up to this lag
}
PEAK_CATEGORIES = ("matched", "matched_unmeasurable", "split", "on_gt", "on_background", "unsupported")
GROUP_STATUS = ("matched", "absorbed", "below_threshold", "stronger_neighbour", "no_cause")
OVERLAP_EDGES = (1.25, 2.0, 5.0)    # snr_iso / snr_eff: isolated | mild | strong | extreme
PEAK_COLUMNS = ("ppm", "height", "sigma_ppm", "gamma_ppm", "fwhm_ppm", "integral", "confidence", "rounds",
                "background", "zero_height", "in_roi")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def git(*command) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *command], text=True, capture_output=True).stdout.strip()


def plain(value):
    """JSON-ready: numpy scalars and arrays as Python values, non-finite floats as null."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(plain(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def environment() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "h5py": h5py.__version__, "script_commit": git("rev-parse", "HEAD"),
            "script_dirty": bool(git("status", "--porcelain"))}


# ---- inputs ---------------------------------------------------------------------

def deeppicker_records() -> dict:
    with h5py.File(DEEPPICKER_H5, "r") as handle:
        records = {key: handle["records/" + key][:] for key in handle["records"]}
    for key in ("group", "source", "status"):
        records[key] = records[key].astype(str)
    return records


def provenance() -> dict:
    with open(DATASET.with_suffix(".provenance.tsv"), encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        return {int(row[0]): dict(zip(header, row)) for row in (line.rstrip("\n").split("\t") for line in handle)}


_HANDLE = None


def deeppicker_rows(start: int, count: int) -> dict:
    global _HANDLE
    if _HANDLE is None:
        _HANDLE = h5py.File(DEEPPICKER_H5, "r")
    return {key: _HANDLE["peaks/" + key][start:start + count] for key in PEAK_COLUMNS}


def load_acf(out: Path) -> np.ndarray:
    return np.asarray(json.loads((out / "noise_psd.json").read_text())["acf"], dtype=float)


# ---- line shapes ------------------------------------------------------------------

def unit_area(sigma, gamma) -> np.ndarray:
    """Area of voigt_unit, the Voigt of height 1 at its centre: sigma sqrt(2 pi) / Re w(i gamma / (sigma sqrt 2))."""
    sigma, gamma = np.broadcast_arrays(np.atleast_1d(np.abs(np.asarray(sigma, dtype=float))),
                                       np.atleast_1d(np.abs(np.asarray(gamma, dtype=float))))
    area = np.pi * gamma
    gauss = sigma > 0
    scale = sigma[gauss] * np.sqrt(2.0)
    area[gauss] = scale * np.sqrt(np.pi) / np.real(wofz(1j * gamma[gauss] / scale))
    return area


def voigt_fwhm(sigma: float, gamma: float) -> float:
    reach = 10.0 * (abs(sigma) + abs(gamma)) + 1e-12
    return 2.0 * brentq(lambda d: voigt_unit(np.array([d]), 0.0, abs(sigma), abs(gamma))[0] - 0.5, 0.0, reach,
                        xtol=1e-15)


_FRACTIONS = {}


def window_fraction(gamma: float, sigma: float, half: float, step: float) -> float:
    """Share of the generator's own Voigt of this shape inside +-half of its centre."""
    key = (gamma, sigma, half, step)
    if key not in _FRACTIONS:
        from spinforge_simulator import voigt_profile
        fine, far = step / 4, 20.0
        x = np.arange(-far, far + fine / 2, fine)
        v = voigt_profile(x, 0.0, 1.0, gamma, sigma)
        # Beyond +-far the profile falls as c / x^2, whose integral from far on is v(far) * far.
        _FRACTIONS[key] = float(v[np.abs(x) <= half].sum() / (v.sum() + 2 * v[-1] * far / fine))
    return _FRACTIONS[key]


def peak_shape(x: np.ndarray, start: int, values: np.ndarray) -> tuple[float, float, float]:
    """Position, height and FWHM of the tallest maximum of a sampled profile, read off a cubic spline."""
    xs = x[start:start + values.size]
    k0 = int(np.argmax(values))
    if values.size < 4 or values[k0] <= 0:
        return float(xs[k0]), float(values[k0]), np.nan
    dense = np.linspace(xs[0], xs[-1], (xs.size - 1) * 10 + 1)
    dv = CubicSpline(xs, values)(dense)
    k = int(np.argmax(dv))
    top = float(dv[k])
    below = dv < top / 2
    left, right = np.flatnonzero(below[:k]), np.flatnonzero(below[k:])
    if left.size == 0 or right.size == 0:
        return float(dense[k]), top, np.nan
    i, j = left[-1], k + right[0]
    x_left = dense[i] + (top / 2 - dv[i]) * (dense[i + 1] - dense[i]) / (dv[i + 1] - dv[i])
    x_right = dense[j - 1] + (top / 2 - dv[j - 1]) * (dense[j] - dense[j - 1]) / (dv[j] - dv[j - 1])
    return float(dense[k]), top, float(x_right - x_left)


# ---- ground truth -------------------------------------------------------------------

def rebuild(data: dict, prep: dict, with_lines: bool) -> dict:
    """Every signal of the record from metadata, rebuilt as gt_components() does, on the trial axis and scale.

    With lines, every Voigt line whose centre lies in the cut is also rebuilt alone (the other
    lines' heights set to zero) and kept with its centre, area and origin. A line's area is its
    integral over a window symmetric about its centre, divided by the share of a Voigt of its
    shape inside that window. A phase adds a dispersive part whose integral over a symmetric
    window vanishes, so this is the area of the absorptive line, the part a peak fit can take.
    """
    from spinforge_simulator import apply_phase_distortion
    from test_roundtrip import rebuild_signal

    metadata, ppm = data["metadata"], data["ppm"]
    shift, scale = float(metadata["reference_shift"]), float(metadata["reference_scale_factor"])
    entries = [(entry, float(entry["concentration"])) for entry in metadata["metabolites_used"]]
    standard = metadata.get("standard_used")
    if standard and standard.get("signals"):
        manual = float(standard["signals"][0].get("manual_standard_scale_factor", 1.0))
        entries.append((standard, float(standard["concentration"]) * manual))
    keep, x, factor = prep["keep"], prep["x"], prep["factor"]
    full_step = float((ppm[-1] - ppm[0]) / (ppm.size - 1))
    half = SETTINGS["area_half_window_ppm"]
    total_full = np.zeros_like(ppm)
    rows, values, worst_split = [], [], 0.0
    for number, (entry, concentration) in enumerate(entries):
        for order, saved in enumerate(entry["signals"]):
            signal = dict(saved)
            for key in PIVOT_KEYS:
                if signal.get(key) is not None:
                    signal[key] = float(signal[key]) - shift
            phase = (signal["global_phase0_deg"], signal["global_phase1_deg"], signal["global_phase_pivot_ppm"])
            profile = apply_phase_distortion(rebuild_signal(ppm, signal, concentration), ppm, *phase) * scale
            total_full += profile
            if not with_lines or not np.any(profile):
                continue
            centres = np.asarray(signal["positions"], dtype=float) - prep["tsp_ppm"]
            inside = (centres >= x[0]) & (centres <= x[-1])
            if not inside.any():
                continue
            fraction = window_fraction(float(signal["gamma"]), float(signal["sigma"]), half, full_step)
            phased = bool(signal.get("phase_applied") or any(signal.get("subpeak_phase0_deg") or [])
                          or signal["global_phase0_deg"] or signal["global_phase1_deg"])
            parts = np.zeros_like(profile)
            for k in range(len(signal["heights"])):
                single = dict(signal, heights=[h if j == k else 0.0 for j, h in enumerate(signal["heights"])])
                part = apply_phase_distortion(rebuild_signal(ppm, single, concentration), ppm, *phase) * scale
                parts += part
                cut = part[keep] * factor
                if not inside[k] or not np.any(cut):
                    continue
                near = np.flatnonzero(np.abs(cut) > 1e-4 * np.abs(cut).max())
                a, b = max(near[0] - 5, 0), min(near[-1] + 6, cut.size)
                lo, hi = np.searchsorted(ppm, [float(signal["positions"][k]) - half, float(signal["positions"][k]) + half])
                area = float(part[lo:hi].sum()) * full_step * factor / fraction
                rows.append((centres[k], area, a, b, phased, number, int(signal.get("signal_index", order)), k,
                             bool(entry.get("standard"))))
                values.append(cut[a:b])
            worst_split = max(worst_split, float(np.abs(parts - profile).max() / np.abs(profile).max()))
    manifest = data["manifest"]
    c, window = float(manifest.get("noise_colored_strength", 0.0)), int(manifest.get("noise_colored_window", 31))
    mix = np.sqrt((1 - c) ** 2 + c ** 2 + 2 * c * (1 - c) / np.sqrt(window)) if c > 0 else 1.0
    expected = float(manifest["noise_level"]) * mix * float(np.abs(total_full).max())
    total = total_full[keep] * factor
    residual_full = (data["intensity"] - data["water"]) - total_full
    residual_cut = prep["y"] - prep["water"] - total
    out = {"total": total, "noise": expected * factor, "residual_cut": residual_cut,
           "noise_ratio_full": float(residual_full.std() / expected),
           "noise_ratio_cut": float(residual_cut.std() / (expected * factor)), "lines_vs_multiplet": worst_split,
           "hmdb": [str(entry["hmdb_id"]) for entry, _ in entries]}
    if with_lines:
        names = ("centre", "area", "a", "b", "phased", "entry", "signal", "line", "standard")
        kinds = (float, float, np.int64, np.int64, bool, np.int32, np.int32, np.int32, bool)
        lines = {name: np.array([row[i] for row in rows], dtype=kind) for i, (name, kind) in enumerate(zip(names, kinds))}
        lines["offset"] = np.concatenate([[0], np.cumsum([v.size for v in values])]).astype(np.int64)
        lines["values"] = np.concatenate(values) if values else np.empty(0)
        lines["height"] = np.array([peak_shape(x, int(a), v)[1] for a, v in zip(lines["a"], values)])
        out["lines"] = lines
    return out


def line_values(lines: dict, i: int) -> np.ndarray:
    return lines["values"][lines["offset"][i]:lines["offset"][i + 1]]


def record_truth(spectrum_id: int, group: str, with_lines: bool = True) -> dict:
    """The record as DeepPicker saw it, its true signal, the true background left after the baseline, and the noise."""
    spec = {"kind": "simulation", "key": group, "group": group}
    data = load_spectrum(spec, {"simulation": DATASET})
    if data["metadata"].get("spectrum_id") != spectrum_id:
        raise ValueError(f"{group} holds spectrum_id {data['metadata'].get('spectrum_id')}, expected {spectrum_id}")
    prep = prepare(spec, data)
    rebuilt = rebuild(data, prep, with_lines)
    x, y = prep["x"], prep["y"]
    step = float((x[-1] - x[0]) / (x.size - 1))
    baseline, _ = arpls_baseline(y, lam=arpls_lambda(CUTOFF_PPM, step))     # as run_arpls() in the batch
    shape = data["metadata"]["line_shape"]
    gamma, sigma = float(shape["gamma_ppm"]), float(shape["sigma_ppm"])
    background = prep["water"] - baseline
    return {"spectrum_id": spectrum_id, "group": group, "data": data, "prep": prep, "x": x, "step": step,
            "baseline": baseline, "gt": rebuilt["total"], "background": background,
            "true": rebuilt["total"] + background, "corrected": y - baseline, "rebuilt": rebuilt,
            "noise": rebuilt["noise"], "lines": rebuilt.get("lines"), "line_gamma": gamma, "line_sigma": sigma,
            "fwhm": voigt_fwhm(sigma, gamma), "unit_area": float(unit_area(sigma, gamma)[0]),
            "line_shape_source": str(shape.get("source", "")), "phase_tier": str(data["metadata"]["phase"]["profile_tier"])}


# ---- groups and the least-squares bound ---------------------------------------------------

def make_groups(lines: dict, x: np.ndarray, fwhm: float, merge_fwhm: float) -> dict:
    """Lines with a positive area, sorted by centre, joined into one group while the gap stays under merge_fwhm x FWHM."""
    positive = np.flatnonzero(lines["area"] > 0)
    order = positive[np.argsort(lines["centre"][positive], kind="stable")]
    names = ("centre", "area", "n_lines", "phased", "a", "b", "top", "height", "fwhm", "main_entry", "first_line")
    groups = {name: [] for name in names}
    values = []
    member_group = np.full(lines["centre"].size, -1, dtype=np.int32)
    if order.size:
        cuts = np.flatnonzero(np.diff(lines["centre"][order]) >= merge_fwhm * fwhm) + 1
        for number, members in enumerate(np.split(order, cuts)):
            a, b = int(lines["a"][members].min()), int(lines["b"][members].max())
            v = np.zeros(b - a)
            for m in members:
                v[lines["a"][m] - a:lines["b"][m] - a] += line_values(lines, m)
            areas = lines["area"][members]
            top, height, width = peak_shape(x, a, v)
            member_group[members] = number
            for name, item in zip(names, (float(np.sum(areas * lines["centre"][members]) / areas.sum()), float(areas.sum()),
                                          members.size, bool(lines["phased"][members].any()), a, b, top, height, width,
                                          int(lines["entry"][members[np.argmax(areas)]]), int(members[0]))):
                groups[name].append(item)
            values.append(v)
    kinds = (float, float, np.int32, bool, np.int64, np.int64, float, float, float, np.int32, np.int64)
    groups = {name: np.array(groups[name], dtype=kind) for name, kind in zip(names, kinds)}
    groups["offset"] = np.concatenate([[0], np.cumsum([v.size for v in values])]).astype(np.int64)
    groups["values"] = np.concatenate(values) if values else np.empty(0)
    groups["in_roi"] = (groups["centre"] >= ROI[0]) & (groups["centre"] <= ROI[1])
    # The tolerance and width ratios need a width; a profile that never falls to half inside its window takes the record's.
    groups["width"] = np.where(np.isfinite(groups["fwhm"]), groups["fwhm"], fwhm)
    groups["line_group"] = member_group
    return groups


def group_values(groups: dict, g: int) -> np.ndarray:
    return groups["values"][groups["offset"][g]:groups["offset"][g + 1]]


def noise_operator(acf: np.ndarray, n: int):
    lags = acf.size - 1
    return sparse.diags([np.full(n - abs(k), acf[abs(k)]) for k in range(-lags, lags + 1)],
                        list(range(-lags, lags + 1)), shape=(n, n), format="csc")


def ls_bound(x: np.ndarray, profiles: list, acf: np.ndarray, noise: float) -> dict:
    """Covariance of an unweighted least-squares fit of a free amplitude scale and shift for every profile.

    profiles: (start index, values) on the grid x. The model is sum a_g P_g(x - d_g) at a = 1,
    d = 0; its Jacobian J = [P_g, -P_g'] is exact for the amplitudes and linearised for the shifts.
    With noise covariance S = noise^2 R, the fit's covariance is (J'J)^-1 J'SJ (J'J)^-1.
    """
    n, count = x.size, len(profiles)
    if count == 0:
        return {k: np.empty(0) for k in ("snr_eff", "snr_iso", "sd_shift", "sd_shift_iso")} | {"singular": 0}
    rows, cols, vals = [], [], []
    for g, (start, v) in enumerate(profiles):
        idx = np.arange(start, start + v.size)
        dv = CubicSpline(x[idx], v).derivative()(x[idx]) if v.size >= 4 else np.gradient(v, x[idx])
        rows += [idx, idx]
        cols += [np.full(v.size, 2 * g), np.full(v.size, 2 * g + 1)]
        vals += [v, -dv]
    jac = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, 2 * count))
    gram = (jac.T @ jac).toarray()
    inner = (jac.T @ (noise_operator(acf, n) @ jac)).toarray()
    d = np.sqrt(np.diag(gram))
    gs, inner_s = gram / np.outer(d, d), inner / np.outer(d, d)
    singular = 0
    try:
        factor = cho_factor(gs)
        cov = cho_solve(factor, cho_solve(factor, inner_s).T).T
        white = cho_solve(factor, np.eye(gs.shape[0]))
    except LinAlgError:
        white = np.linalg.pinv(gs, rcond=1e-12, hermitian=True)
        cov, singular = white @ inner_s @ white, 1
    var = noise ** 2 * np.diag(cov) / d ** 2
    var_white = noise ** 2 * np.diag(white) / d ** 2
    iso, iso_white = np.empty((count, 2)), np.empty((count, 2))
    for g in range(count):
        s = slice(2 * g, 2 * g + 2)
        inv = np.linalg.inv(gram[s, s])
        iso[g] = noise ** 2 * np.diag(inv @ inner[s, s] @ inv)
        iso_white[g] = noise ** 2 * np.diag(inv)

    def root(v):
        return np.sqrt(np.where(v > 0, v, np.nan))
    # With white noise (S = noise^2 I) the same fit has covariance noise^2 (J'J)^-1: neighbours can only
    # worsen a group, so the ratio of the two measures overlap alone. With the true noise they can also
    # improve it, because their tails take up the smoothed part of the noise like a local baseline.
    return {"snr_eff": 1 / root(var[0::2]), "snr_iso": 1 / root(iso[:, 0]), "sd_shift": root(var[1::2]),
            "sd_shift_iso": root(iso[:, 1]), "snr_eff_white": 1 / root(var_white[0::2]),
            "snr_iso_white": 1 / root(iso_white[:, 0]), "singular": singular}


def add_bound(groups: dict, x: np.ndarray, acf: np.ndarray, noise: float) -> dict:
    bound = ls_bound(x, [(int(groups["a"][g]), group_values(groups, g)) for g in range(groups["centre"].size)], acf, noise)
    groups.update({k: v for k, v in bound.items() if k != "singular"})
    # Overlap class from geometry alone (decision of 2026-10-16): the white-noise ratio.
    groups["inflation"] = groups["snr_iso_white"] / groups["snr_eff_white"]
    groups["inflation_true_noise"] = groups["snr_iso"] / groups["snr_eff"]
    groups["overlap_class"] = np.searchsorted(OVERLAP_EDGES, groups["inflation"]).astype(np.int8)
    return {"singular": bound["singular"]}


# ---- DeepPicker peaks and the comparison -------------------------------------------------------

def deeppicker_peaks(rows: dict, x: np.ndarray, start: int) -> dict:
    """The record's nonzero peaks with their profiles on the cut, drawn as collect() draws them."""
    use = np.flatnonzero(~rows["zero_height"].astype(bool))
    step = float((x[-1] - x[0]) / (x.size - 1))
    peaks = {"row": (start + use).astype(np.int64), "centre": rows["ppm"][use].astype(float),
             "height": rows["height"][use].astype(float), "sigma": np.abs(rows["sigma_ppm"][use]).astype(float),
             "gamma": np.abs(rows["gamma_ppm"][use]).astype(float), "fwhm": rows["fwhm_ppm"][use].astype(float),
             "in_roi": rows["in_roi"][use].astype(bool), "background": rows["background"][use].astype(np.int8),
             "rounds": rows["rounds"][use].astype(np.int16), "confidence": rows["confidence"][use].astype(np.float32),
             "integral": rows["integral"][use].astype(float)}
    return with_profiles(peaks, x, step)


def with_profiles(peaks: dict, x: np.ndarray, step: float) -> dict:
    peaks["area"] = peaks["height"] * unit_area(peaks["sigma"], peaks["gamma"])
    reach = np.maximum(4.3 * peaks["sigma"] + 100.0 * peaks["gamma"], 5 * step)
    peaks["a"] = np.searchsorted(x, peaks["centre"] - reach).astype(np.int64)
    peaks["b"] = np.searchsorted(x, peaks["centre"] + reach).astype(np.int64)
    peaks["profiles"] = [h * voigt_unit(x[a:b], c, s, g) for h, c, s, g, a, b in
                         zip(peaks["height"], peaks["centre"], peaks["sigma"], peaks["gamma"], peaks["a"], peaks["b"])]
    return peaks


def shared_area(a1: int, v1: np.ndarray, a2: int, v2: np.ndarray, step: float) -> float:
    lo, hi = max(a1, a2), min(a1 + v1.size, a2 + v2.size)
    if hi <= lo:
        return 0.0
    return float(np.minimum(v1[lo - a1:hi - a1], np.maximum(v2[lo - a2:hi - a2], 0.0)).sum()) * step


def support(truth: dict, peaks: dict, tool_noise: float) -> dict:
    """Where each peak's area comes from, point by point.

    The part of the profile up to the true corrected spectrum T+ = (GT + water - baseline)+ is
    supported and is shared between GT and background in proportion to their positive parts;
    the rest is unsupported. Without ground truth the corrected data stand in for T+, with
    free_noise_k x tool noise allowed above them.
    """
    step = truth["step"]
    true_pos, gt_pos = np.maximum(truth["true"], 0), np.maximum(truth["gt"], 0)
    bg_pos, data_pos = np.maximum(truth["background"], 0), np.maximum(truth["corrected"], 0)
    allowance = SETTINGS["free_noise_k"] * tool_noise
    count = peaks["centre"].size
    out = {k: np.zeros(count) for k in ("window_area", "f_gt", "f_bg", "f_unsup", "unsup_area", "free_f", "free_area")}
    for j, (a, p) in enumerate(zip(peaks["a"], peaks["profiles"])):
        b = a + p.size
        total = float(p.sum())
        if total <= 0:
            continue
        s = np.minimum(p, true_pos[a:b])
        g, r = gt_pos[a:b], bg_pos[a:b]
        share = np.divide(g, g + r, out=np.zeros_like(g), where=(g + r) > 0)
        unsup = float((p - s).sum())
        free = float(np.maximum(p - data_pos[a:b] - allowance, 0.0).sum())
        out["window_area"][j] = total * step
        out["f_gt"][j], out["f_bg"][j] = float((s * share).sum()) / total, float((s * (1 - share)).sum()) / total
        out["f_unsup"][j], out["unsup_area"][j] = unsup / total, unsup * step
        out["free_f"][j], out["free_area"][j] = free / total, free * step
    return out


def absurd_flags(truth: dict, peaks: dict, sup: dict, tool_noise: float) -> dict:
    """A peak is absurd when at least half of its area lies above everything there is, and that part is no
    smaller than the area of a line absurd_line_sigma noise tall. The free version uses the tool's noise and the
    median width and area of the record's own peaks instead of the truth."""
    line = SETTINGS["absurd_line_sigma"]
    in_roi = peaks["in_roi"]
    median_unit = float(np.median(unit_area(peaks["sigma"][in_roi], peaks["gamma"][in_roi]))) if in_roi.any() else np.nan
    median_fwhm = float(np.median(peaks["fwhm"][in_roi])) if in_roi.any() else np.nan
    return {"unsup_norm": sup["unsup_area"] / (truth["noise"] * truth["fwhm"]),
            "absurd": (sup["f_unsup"] >= SETTINGS["absurd_fraction"]) & (sup["unsup_area"] >= line * truth["noise"] * truth["unit_area"]),
            "free_norm": sup["free_area"] / (tool_noise * median_fwhm),
            "free_absurd": (sup["free_f"] >= SETTINGS["absurd_fraction"]) & (sup["free_area"] >= line * tool_noise * median_unit),
            "median_unit_area": median_unit, "median_fwhm": median_fwhm}


def pair(groups: dict, peaks: dict, step: float, tolerance_fwhm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-to-one pairs within the tolerance, chosen to maximise the total shared area."""
    count_g, count_p = groups["centre"].size, peaks["centre"].size
    peak_group, group_peak = np.full(count_p, -1, dtype=np.int64), np.full(count_g, -1, dtype=np.int64)
    weights = np.zeros((count_p, count_g))
    if count_g == 0 or count_p == 0:
        return peak_group, group_peak, weights
    tolerance = tolerance_fwhm * groups["width"]
    reach = float(tolerance.max())
    centres = groups["centre"]
    for j, c in enumerate(peaks["centre"]):
        lo, hi = np.searchsorted(centres, [c - reach, c + reach])
        for g in range(lo, hi):
            if abs(c - centres[g]) <= tolerance[g]:
                weights[j, g] = shared_area(int(peaks["a"][j]), peaks["profiles"][j], int(groups["a"][g]),
                                            group_values(groups, g), step)
    for j, g in zip(*linear_sum_assignment(weights, maximize=True)):
        if weights[j, g] > 0:
            peak_group[j], group_peak[g] = g, j
    return peak_group, group_peak, weights


def compare(truth: dict, groups: dict, peaks: dict, tool_noise: float, settings: dict = SETTINGS) -> dict:
    """Pairs, the peaks' categories, the missed groups' reasons and the pairs' errors."""
    x, step = truth["x"], truth["step"]
    count_g, count_p = groups["centre"].size, peaks["centre"].size
    measurable = groups["snr_eff"] >= settings["measurable_snr"]
    peak_group, group_peak, weights = pair(groups, peaks, step, settings["tolerance_fwhm"])
    paired_p, paired_g = peak_group >= 0, group_peak >= 0
    sup = support(truth, peaks, tool_noise)
    flags = absurd_flags(truth, peaks, sup, tool_noise)

    # Unpaired peaks: a split when at least half of the peak lies under a paired group.
    split_group = np.full(count_p, -1, dtype=np.int64)
    ends_g = groups["a"] + np.diff(groups["offset"])
    for j in np.flatnonzero(~paired_p):
        a, p = int(peaks["a"][j]), peaks["profiles"][j]
        near = np.flatnonzero(paired_g & (groups["a"] < a + p.size) & (ends_g > a))
        if near.size and sup["window_area"][j] > 0:
            overlap = [shared_area(a, p, int(groups["a"][g]), group_values(groups, g), step) for g in near]
            best = int(np.argmax(overlap))
            if overlap[best] >= settings["split_overlap"] * sup["window_area"][j]:
                split_group[j] = near[best]
    category = np.full(count_p, -1, dtype=np.int8)
    category[paired_p] = np.where(measurable[peak_group[paired_p]], 0, 1)
    rest = ~paired_p
    category[rest & (split_group >= 0)] = 2
    free = rest & (split_group < 0)
    category[free & (sup["f_unsup"] >= 0.5)] = 5
    supported = free & (sup["f_unsup"] < 0.5)
    category[supported & (sup["f_gt"] >= sup["f_bg"])] = 3
    category[supported & (sup["f_gt"] < sup["f_bg"])] = 4

    # Unpaired groups: covered by area the paired peaks carry beyond the other GT signal and the background?
    excess_source = np.zeros(x.size)
    for j in np.flatnonzero(paired_p):
        a = int(peaks["a"][j])
        excess_source[a:a + peaks["profiles"][j].size] += peaks["profiles"][j]
    ends_p = peaks["a"] + np.array([p.size for p in peaks["profiles"]], dtype=np.int64)
    cover, absorbed_by = np.zeros(count_g), np.full(count_g, -1, dtype=np.int64)
    for g in np.flatnonzero(~paired_g):
        a, v = int(groups["a"][g]), group_values(groups, g)
        b = a + v.size
        explained = np.maximum(truth["gt"][a:b] - v + truth["background"][a:b], 0.0)
        excess = np.maximum(excess_source[a:b] - explained, 0.0)
        positive = np.maximum(v, 0.0)
        cover[g] = float(np.minimum(positive, excess).sum() / positive.sum()) if positive.sum() > 0 else 0.0
        # The absorbing peak is the paired peak whose area beyond its own group covers this group most.
        best, weight = -1, 0.0
        for j in np.flatnonzero(paired_p & (peaks["a"] < b) & (ends_p > a)):
            pa, pv = int(peaks["a"][j]), peaks["profiles"][j]
            own = int(peak_group[j])
            oa, ov = int(groups["a"][own]), group_values(groups, own)
            lo, hi = max(a, pa), min(b, pa + pv.size)
            mine = np.zeros(hi - lo)
            olo, ohi = max(lo, oa), min(hi, oa + ov.size)
            if ohi > olo:
                mine[olo - lo:ohi - lo] = np.maximum(ov[olo - oa:ohi - oa], 0.0)
            extra = np.maximum(pv[lo - pa:hi - pa] - mine, 0.0)
            found = float(np.minimum(positive[lo - a:hi - a], extra).sum())
            if found > weight:
                best, weight = int(j), found
        absorbed_by[g] = best
    # Absorption counts only into a neighbouring peak, one whose centre lies within its own FWHM of the group
    # (decision of 2026-10-16); cover by a distant peak's tail is kept as a flag.
    neighbour = np.zeros(count_g, dtype=bool)
    has = absorbed_by >= 0
    neighbour[has] = np.abs(peaks["centre"][absorbed_by[has]] - groups["centre"][has]) <= peaks["fwhm"][absorbed_by[has]]
    covered = cover >= settings["absorbed_cover"]
    covered_far = covered & ~neighbour & ~paired_g
    distance = settings["stronger_distance_fwhm"] * truth["fwhm"]
    stronger = np.zeros(count_g)
    for g, c in enumerate(groups["centre"]):
        lo, hi = np.searchsorted(groups["centre"], [c - distance, c + distance])
        others = [h for h in range(lo, hi) if h != g]
        if others and groups["height"][g] > 0:
            stronger[g] = float(groups["height"][others].max() / groups["height"][g])
    # On a flank (decision of 2026-10-16): the other lines' signal at the group's maximum is at least its height.
    top = np.clip(np.searchsorted(x, groups["top"]), 0, x.size - 1)
    own = np.array([group_values(groups, g)[top[g] - groups["a"][g]] if groups["a"][g] <= top[g] < groups["a"][g]
                    + groups["offset"][g + 1] - groups["offset"][g] else 0.0 for g in range(count_g)])
    on_flank = (truth["gt"][top] - own) >= groups["height"]
    below = groups["height"] < settings["pick_scale"] * tool_noise
    status = np.zeros(count_g, dtype=np.int8)
    missing = ~paired_g
    status[missing] = 4
    status[missing & ((stronger >= settings["stronger_ratio"]) | on_flank)] = 3
    status[missing & below] = 2
    status[missing & covered & neighbour] = 1
    absorbed_by[status != 1] = -1

    # Errors of the pairs.
    names = ("dppm", "z_shift", "area_ratio", "area_ratio_absorbed", "fwhm_ratio_group", "fwhm_ratio_record", "height_ratio")
    errors = {name: np.full(count_p, np.nan) for name in names}
    js = np.flatnonzero(paired_p)
    gs = peak_group[js]
    absorbed_area = np.zeros(count_p)
    taken = (status == 1) & (absorbed_by >= 0)
    np.add.at(absorbed_area, absorbed_by[taken], groups["area"][taken])
    errors["dppm"][js] = peaks["centre"][js] - groups["centre"][gs]
    errors["z_shift"][js] = errors["dppm"][js] / groups["sd_shift"][gs]
    errors["area_ratio"][js] = peaks["area"][js] / groups["area"][gs]
    errors["area_ratio_absorbed"][js] = peaks["area"][js] / (groups["area"][gs] + absorbed_area[js])
    errors["fwhm_ratio_group"][js] = peaks["fwhm"][js] / groups["width"][gs]
    errors["fwhm_ratio_record"] = peaks["fwhm"] / truth["fwhm"]
    errors["height_ratio"][js] = peaks["height"][js] / groups["height"][gs]
    return {"measurable": measurable, "peak_group": peak_group, "group_peak": group_peak, "split_group": split_group,
            "category": category, "status": status, "cover": cover, "absorbed_by": absorbed_by, "stronger": stronger,
            "on_flank": on_flank, "covered_far": covered_far, "below_threshold": below, "support": sup, "flags": flags,
            "errors": errors}


def nearest_distance(centres: np.ndarray) -> np.ndarray:
    order = np.argsort(centres)
    sorted_c = centres[order]
    gaps = np.diff(sorted_c)
    near = np.full(centres.size, np.nan)
    if centres.size > 1:
        near[order] = np.minimum(np.concatenate([[np.inf], gaps]), np.concatenate([gaps, [np.inf]]))
    return near


def record_summary(truth: dict, groups: dict, peaks: dict, result: dict, tool_noise: float) -> dict:
    g_roi, p_roi = groups["in_roi"], peaks["in_roi"]
    measurable = result["measurable"] & g_roi
    paired = result["group_peak"] >= 0
    lines = truth["lines"]
    category, status = result["category"], result["status"]
    area_measurable = groups["area"][measurable].sum()
    return {
        "lines_roi": int(((lines["centre"] >= ROI[0]) & (lines["centre"] <= ROI[1])).sum()),
        "groups_roi": int(g_roi.sum()), "groups_multi_roi": int((g_roi & (groups["n_lines"] >= 2)).sum()),
        "measurable_roi": int(measurable.sum()), "peaks_roi": int(p_roi.sum()),
        "paired_measurable": int((measurable & paired).sum()),
        "recall": float((measurable & paired).sum() / measurable.sum()) if measurable.any() else np.nan,
        "recall_with_absorbed": float((measurable & (paired | (status == 1))).sum() / measurable.sum()) if measurable.any() else np.nan,
        "area_recall": float(groups["area"][measurable & paired].sum() / area_measurable) if area_measurable > 0 else np.nan,
        "precision": float(np.isin(category[p_roi], (0, 1)).sum() / p_roi.sum()) if p_roi.any() else np.nan,
        "categories_roi": {name: int((category[p_roi] == k).sum()) for k, name in enumerate(PEAK_CATEGORIES)},
        "status_measurable": {name: int((status[measurable] == k).sum()) for k, name in enumerate(GROUP_STATUS)},
        "missed_measurable_on_flank": int((measurable & ~paired & result["on_flank"]).sum()),
        "missed_measurable_covered_far": int((measurable & result["covered_far"]).sum()),
        "absurd_roi": int((result["flags"]["absurd"] & p_roi).sum()),
        "free_absurd_roi": int((result["flags"]["free_absurd"] & p_roi).sum()),
        "absurd_area_share": float(result["support"]["unsup_area"][result["flags"]["absurd"] & p_roi].sum()
                                   / max(peaks["area"][p_roi].sum(), 1e-300)),
        "tool_noise": tool_noise, "noise": truth["noise"], "noise_ratio_full": truth["rebuilt"]["noise_ratio_full"],
        "noise_ratio_cut": truth["rebuilt"]["noise_ratio_cut"], "line_fwhm": truth["fwhm"], "line_gamma": truth["line_gamma"],
        "line_sigma": truth["line_sigma"], "line_shape_source": truth["line_shape_source"], "phase_tier": truth["phase_tier"],
        "lines_vs_multiplet": truth["rebuilt"]["lines_vs_multiplet"],
    }


# ---- one record ---------------------------------------------------------------------------

def measure_record(job: dict, acf: np.ndarray, settings: dict = SETTINGS) -> tuple[dict, dict]:
    """The full measure of one record: its summary and its line, group and peak tables."""
    truth = record_truth(job["spectrum_id"], job["group"], with_lines=True)
    prep = truth["prep"]
    checks = {"tsp_ppm_equal": prep["tsp_ppm"] == job["tsp_ppm"], "factor_equal": prep["factor"] == job["factor"]}
    groups = make_groups(truth["lines"], truth["x"], truth["fwhm"], settings["merge_fwhm"])
    checks.update(add_bound(groups, truth["x"], acf, truth["noise"]))
    peaks = deeppicker_peaks(deeppicker_rows(job["peak_start"], job["peak_count"]), truth["x"], job["peak_start"])
    result = compare(truth, groups, peaks, job["tool_noise"], settings)
    summary = record_summary(truth, groups, peaks, result, job["tool_noise"]) | {"checks": checks}
    lines = truth["lines"]
    tables = {
        "line_centre": lines["centre"], "line_area": lines["area"], "line_height": lines["height"],
        "line_phased": lines["phased"], "line_entry": lines["entry"], "line_group": groups["line_group"],
        "line_in_roi": (lines["centre"] >= ROI[0]) & (lines["centre"] <= ROI[1]),
        "line_nearest": nearest_distance(lines["centre"]),
        **{"group_" + k: groups[k] for k in ("centre", "area", "n_lines", "phased", "top", "height", "fwhm", "width",
                                             "main_entry", "in_roi", "snr_eff", "snr_iso", "sd_shift", "sd_shift_iso",
                                             "snr_eff_white", "snr_iso_white", "inflation", "inflation_true_noise",
                                             "overlap_class")},
        "group_measurable": result["measurable"], "group_peak": result["group_peak"], "group_status": result["status"],
        "group_cover": result["cover"], "group_absorbed_by": result["absorbed_by"], "group_stronger": result["stronger"],
        "group_on_flank": result["on_flank"], "group_covered_far": result["covered_far"],
        "group_below_threshold": result["below_threshold"], "group_nearest": nearest_distance(groups["centre"]),
        **{"peak_" + k: peaks[k] for k in ("row", "centre", "height", "sigma", "gamma", "fwhm", "area", "in_roi",
                                           "background", "rounds", "confidence", "integral")},
        "peak_group": result["peak_group"], "peak_split_group": result["split_group"], "peak_category": result["category"],
        "peak_nearest": nearest_distance(peaks["centre"]),
        **{"peak_" + k: result["support"][k] for k in ("f_gt", "f_bg", "f_unsup", "unsup_area", "free_f", "free_area")},
        **{"peak_" + k: result["flags"][k] for k in ("unsup_norm", "absurd", "free_norm", "free_absurd")},
        **{"peak_" + k: v for k, v in result["errors"].items()},
    }
    summary["hmdb"] = truth["rebuilt"]["hmdb"]
    return summary, tables


def screen_record(job: dict) -> tuple[dict, dict]:
    """The absurd-fit indicator of one record, aligned with its rows in the DeepPicker file (zero rows NaN)."""
    truth = record_truth(job["spectrum_id"], job["group"], with_lines=False)
    rows = deeppicker_rows(job["peak_start"], job["peak_count"])
    peaks = deeppicker_peaks(rows, truth["x"], job["peak_start"])
    sup = support(truth, peaks, job["tool_noise"])
    flags = absurd_flags(truth, peaks, sup, job["tool_noise"])
    local = peaks["row"] - job["peak_start"]
    columns = {}
    for name, values in (("f_unsup", sup["f_unsup"]), ("unsup_norm", flags["unsup_norm"]), ("f_gt", sup["f_gt"]),
                         ("f_bg", sup["f_bg"]), ("free_f", sup["free_f"]), ("free_norm", flags["free_norm"])):
        column = np.full(job["peak_count"], np.nan, dtype=np.float32)
        column[local] = values
        columns[name] = column
    for name in ("absurd", "free_absurd"):
        column = np.zeros(job["peak_count"], dtype=bool)
        column[local] = flags[name]
        columns[name] = column
    in_roi = peaks["in_roi"]
    area = peaks["area"][in_roi].sum()
    summary = {
        "peaks_roi": int(in_roi.sum()), "absurd_roi": int((flags["absurd"] & in_roi).sum()),
        "absurd_area_share": float(sup["unsup_area"][flags["absurd"] & in_roi].sum() / area) if area > 0 else np.nan,
        "max_unsup_norm": float(np.max(flags["unsup_norm"][in_roi])) if in_roi.any() else np.nan,
        "free_absurd_roi": int((flags["free_absurd"] & in_roi).sum()),
        "free_absurd_area_share": float(sup["free_area"][flags["free_absurd"] & in_roi].sum() / area) if area > 0 else np.nan,
        "both_absurd_roi": int((flags["absurd"] & flags["free_absurd"] & in_roi).sum()),
        "tool_noise": job["tool_noise"], "noise": truth["noise"], "noise_ratio_cut": truth["rebuilt"]["noise_ratio_cut"],
        "line_fwhm": truth["fwhm"], "line_shape_source": truth["line_shape_source"], "phase_tier": truth["phase_tier"],
        "tsp_ppm_equal": bool(truth["prep"]["tsp_ppm"] == job["tsp_ppm"]),
        "factor_equal": bool(truth["prep"]["factor"] == job["factor"]),
    }
    return summary, columns


# ---- parallel runs with resumable parts --------------------------------------------------------

def part_path(out: Path, stage: str, group: str) -> Path:
    return out / "parts" / stage / f"{group}.npz"


def read_part(path: Path) -> tuple[dict | None, dict]:
    try:
        with np.load(path, allow_pickle=False) as part:
            return json.loads(str(part["summary"])), {k: part[k] for k in part.files if k != "summary"}
    except (OSError, ValueError, KeyError):
        return None, {}


def run_job(job: dict) -> dict:
    """One record of a stage, written as a part file; a failure is recorded in the part and retried next time."""
    start = time.perf_counter()
    summary, tables = {"spectrum_id": job["spectrum_id"], "group": job["group"], "status": "ok", "message": ""}, {}
    try:
        if job["stage"] == "measure":
            found, tables = measure_record(job, np.asarray(job["acf"]))
        elif job["stage"] == "screen":
            found, tables = screen_record(job)
        else:
            found, tables = sensitivity_record(job, np.asarray(job["acf"]))
        summary.update(found)
    except Exception as error:   # noqa: BLE001 -- recorded in the part and retried on the next run
        summary.update(status="failed", message=f"{type(error).__name__}: {error}")
        tables = {}
    summary["seconds"] = round(time.perf_counter() - start, 2)
    target = Path(job["part"])
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, summary=np.array(json.dumps(plain(summary))), **tables)
    os.replace(temporary, target)
    return summary


def run_stage(out: Path, stage: str, jobs: list, workers: int) -> list:
    log = out / "progress.log"

    def note(text: str) -> None:
        line = f"{utc_now()} {stage}: {text}"
        print(line, flush=True)
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    for job in jobs:
        job.update(stage=stage, part=str(part_path(out, stage, job["group"])))
    pending = [job for job in jobs if (read_part(Path(job["part"]))[0] or {}).get("status") != "ok"]
    if pending:
        note(f"{len(pending)} of {len(jobs)} records to compute, {workers} processes, "
             f"script {git('rev-parse', '--short', 'HEAD')}{' (dirty)' if git('status', '--porcelain') else ''}")
        start, done, failed = time.time(), 0, []
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            for future in as_completed([pool.submit(run_job, job) for job in pending]):
                summary = future.result()
                done += 1
                if summary["status"] != "ok":
                    failed.append(summary["group"])
                    note(f"FAILED {summary['group']}: {summary['message']}")
                if done % 200 == 0 or done == len(pending):
                    rate = done / (time.time() - start)
                    note(f"{done}/{len(pending)} done, {len(failed)} failed, {rate * 60:.1f} per minute")
    return [read_part(Path(job["part"])) for job in jobs]


def jobs_for(ids, records: dict, acf=None) -> list:
    position = {int(s): i for i, s in enumerate(records["spectrum_id"])}
    jobs = []
    for spectrum_id in ids:
        i = position[int(spectrum_id)]
        jobs.append({"spectrum_id": int(spectrum_id), "group": str(records["group"][i]),
                     "peak_start": int(records["peak_start"][i]), "peak_count": int(records["peak_count"][i]),
                     "tool_noise": float(records["tool_noise"][i]), "tsp_ppm": float(records["tsp_ppm"][i]),
                     "factor": float(records["factor"][i]), **({"acf": acf.tolist()} if acf is not None else {})})
    return jobs


# ---- stages -------------------------------------------------------------------------------

def stage_select(out: Path) -> int:
    target = out / "selection.json"
    if target.exists():
        print(f"FAIL: {target} exists; a selection is never redrawn")
        return 1
    records = deeppicker_records()
    ok = np.sort(records["spectrum_id"][records["status"] == "ok"]).astype(int)
    drawn = np.random.default_rng(SAMPLE_SEED).choice(ok, size=SAMPLE_SIZE, replace=False).astype(int)
    origin = provenance()
    shapes = {}
    for i in drawn:
        shapes[origin[int(i)]["line_shape_source"]] = shapes.get(origin[int(i)]["line_shape_source"], 0) + 1
    out.mkdir(parents=True, exist_ok=True)
    write_json(target, {
        "recorded_at": utc_now(),
        "rule": f"numpy.random.default_rng({SAMPLE_SEED}).choice(sorted ok spectrum ids, size={SAMPLE_SIZE}, replace=False)",
        "seed": SAMPLE_SEED, "population": "records with status ok in " + str(DEEPPICKER_H5), "population_size": int(ok.size),
        "drawn_order": drawn, "sorted": np.sort(drawn), "line_shape_sources": dict(sorted(shapes.items())),
        "trial_records_in_sample": [int(i) for i in TRIAL if i in set(drawn.tolist())],
        "development_records_in_sample": [int(i) for i in DEVELOPMENT if i in set(drawn.tolist())]})
    print(f"selection: {target}: {SAMPLE_SIZE} of {ok.size}; per line shape {min(shapes.values())}-{max(shapes.values())}")
    return 0


def stage_noise(out: Path) -> int:
    """Autocorrelation and power spectrum of the true noise: input - water - every rebuilt signal, on the cut."""
    records = deeppicker_records()
    residuals, ratios = [], []
    for job in jobs_for(DEVELOPMENT, records):
        truth = record_truth(job["spectrum_id"], job["group"], with_lines=False)
        residuals.append(truth["rebuilt"]["residual_cut"] / truth["noise"])
        ratios.append((truth["rebuilt"]["noise_ratio_full"], truth["rebuilt"]["noise_ratio_cut"]))
    lags = SETTINGS["acf_lags"]
    acov = np.mean([[np.dot(r[:r.size - k] - r.mean(), r[k:] - r.mean()) / r.size for k in range(lags + 1)]
                    for r in residuals], axis=0)
    acf = acov / acov[0]
    freq = np.linspace(0, 0.5, 2001)
    kernel_spectrum = acf[0] + 2 * np.sum(acf[1:, None] * np.cos(2 * np.pi * np.arange(1, lags + 1)[:, None] * freq), axis=0)
    f, psd = welch(np.concatenate(residuals), nperseg=1024, noverlap=512, detrend="constant")
    psd_white = psd / 2.0      # one-sided: unit-variance white noise has 2
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "noise_residuals.npz", residuals=np.array(residuals), spectrum_ids=np.array(DEVELOPMENT))
    write_json(out / "noise_psd.json", {
        "created_at": utc_now(), "records": DEVELOPMENT,
        "what": "residual input - water - all rebuilt signals on the cut, divided by the configured noise of its record",
        "acf": acf, "lags": lags, "variance_vs_configured": float(acov[0]),
        "noise_ratio_full": [r[0] for r in ratios], "noise_ratio_cut": [r[1] for r in ratios],
        "kernel_spectrum_min": float(kernel_spectrum.min()), "kernel_spectrum_max": float(kernel_spectrum.max()),
        "welch_frequency_cycles_per_point": f, "welch_psd_relative_to_white": psd_white,
        "psd_band_0.04_0.06_mean": float(psd_white[(f >= 0.04) & (f < 0.06)].mean()),
        "psd_min": float(psd_white.min()), "psd_min_frequency": float(f[np.argmin(psd_white)]),
        "psd_below_0.005_mean": float(psd_white[f < 0.005].mean()),
    })
    print(f"noise: acf[1] {acf[1]:.3f}, acf[15] {acf[15]:.3f}, acf[16] {acf[16]:.3f}; cut variance / configured "
          f"{acov[0]:.4f}; truncated-kernel spectrum min {kernel_spectrum.min():.4f}; PSD min {psd_white.min():.4f} at "
          f"{f[np.argmin(psd_white)]:.4f} cycles/point")
    return 0


def stage_check(out: Path) -> int:
    """Reproduction on the development records and continuity with the fit trial's numbers."""
    from spinforge_simulator import voigt_profile
    records = deeppicker_records()
    report = {"created_at": utc_now(), "development": [], "trial": []}
    for job in jobs_for(DEVELOPMENT, records):
        truth = record_truth(job["spectrum_id"], job["group"], with_lines=True)
        prep, folder = truth["prep"], DEEPPICKER_DIR / "tool_files/csf_c3" / job["group"]
        stored = np.loadtxt(folder / "baseline.txt")[::-1]
        fit = collect(folder, prep, json.loads((folder / "commands.json").read_text()))
        rows = deeppicker_rows(job["peak_start"], job["peak_count"])
        tool = {"ppm": np.array([p["ppm"] for p in fit["peaks"]]), "height": np.array([p["height"] for p in fit["peaks"]]),
                "sigma_ppm": np.array([p["sigma_points"] for p in fit["peaks"]]) * truth["step"],
                "gamma_ppm": np.array([p["gamma_points"] for p in fit["peaks"]]) * truth["step"]}
        peaks_equal = all(np.array_equal(tool[k], rows[k]) for k in tool)
        trial_lines = gt_components(truth["data"], prep)["lines"]
        lines, worst, unmatched = truth["lines"], 0.0, 0
        starts = {}
        for i, (a, b) in enumerate(zip(lines["a"], lines["b"])):
            starts.setdefault((int(a), int(b - a)), []).append(i)
        for seg_x, seg_y in trial_lines:
            # Lines of different signals can share a window, so the closest one with that window is the counterpart.
            key = (int(np.searchsorted(truth["x"], seg_x[0])), seg_y.size)
            if key not in starts:
                unmatched += 1
                continue
            worst = max(worst, min(float(np.abs(line_values(lines, i) - seg_y).max() / np.abs(seg_y).max())
                                   for i in starts[key]))
        grid = np.linspace(-0.05, 0.05, 20001)
        generator = voigt_profile(grid, 0.0, 1.0, truth["line_gamma"], truth["line_sigma"])
        shape_dev = float(np.abs(generator / generator.max() - voigt_unit(grid, 0.0, truth["line_sigma"], truth["line_gamma"])).max())
        report["development"].append({
            "spectrum_id": job["spectrum_id"], "tsp_ppm_equal": prep["tsp_ppm"] == job["tsp_ppm"],
            "factor_equal": prep["factor"] == job["factor"], "baseline_equal": bool(np.array_equal(stored, truth["baseline"])),
            "baseline_max_abs_diff": float(np.abs(stored - truth["baseline"]).max()),
            "peaks_equal": peaks_equal, "peaks": int(job["peak_count"]),
            "lines_vs_gt_components_max_relative": worst, "gt_components_lines": len(trial_lines),
            "gt_components_lines_not_found": unmatched, "lines_in_cut": int(lines["centre"].size),
            "lines_vs_multiplet": truth["rebuilt"]["lines_vs_multiplet"],
            "generator_voigt_vs_voigt_unit_max": shape_dev,
            "noise_ratio_full": truth["rebuilt"]["noise_ratio_full"], "noise_ratio_cut": truth["rebuilt"]["noise_ratio_cut"]})
        print(f"check {job['group']}: baseline {report['development'][-1]['baseline_equal']}, peaks {peaks_equal}, "
              f"lines {worst:.1e} ({unmatched} not found), shape {shape_dev:.1e}, noise {truth['rebuilt']['noise_ratio_full']:.4f}")
    # Continuity with the trial: maxima of GT components above 20 sigma with a nonzero peak within 2 mppm.
    for job in jobs_for(TRIAL, records):
        truth = record_truth(job["spectrum_id"], job["group"], with_lines=False)
        components = gt_components(truth["data"], truth["prep"])["components"]
        rows = deeppicker_rows(job["peak_start"], job["peak_count"])
        centres = rows["ppm"][~rows["zero_height"].astype(bool)]
        found = {}
        for label, sigma in (("configured noise", truth["noise"]), ("tool noise", job["tool_noise"])):
            maxima = np.concatenate([c["maxima"][c["maxima_heights"] > 20 * sigma] for c in components] or [np.empty(0)])
            maxima = maxima[(maxima >= ROI[0]) & (maxima <= ROI[1])]
            hit = sum(bool(np.any(np.abs(centres - m) <= 2e-3)) for m in maxima)
            found[label] = {"maxima": int(maxima.size), "with_peak_within_2_mppm": int(hit)}
        report["trial"].append({"spectrum_id": job["spectrum_id"], **found})
        print(f"trial {job['group']}: {found}")
    write_json(out / "checks.json", report)
    dev = report["development"]
    ok = all(d["baseline_equal"] and d["peaks_equal"] and d["tsp_ppm_equal"] and d["factor_equal"]
             and d["lines_vs_gt_components_max_relative"] <= 1e-12 for d in dev)
    print("checks:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def stage_measure(out: Path, workers: int) -> int:
    selection = json.loads((out / "selection.json").read_text())
    records = deeppicker_records()
    acf = load_acf(out)
    ids = [int(i) for i in selection["sorted"]] + [i for i in TRIAL if i not in set(selection["sorted"])]
    parts = run_stage(out, "measure", jobs_for(ids, records, acf), workers)
    failed = [s["group"] for s, _ in parts if s is None or s["status"] != "ok"]
    if failed:
        print(f"{len(failed)} records failed: {', '.join(failed[:10])}; run again to retry")
        return 1
    consolidate_measure(out, parts, set(int(i) for i in selection["sorted"]))
    return 0


def consolidate_measure(out: Path, parts: list, sample: set) -> None:
    """One HDF5: /lines, /groups, /peaks and /records; indices between tables point at rows of this file."""
    tables = {"lines": {}, "groups": {}, "peaks": {}}
    records = []
    offsets = {"lines": 0, "groups": 0, "peaks": 0}
    for summary, arrays in parts:
        counts = {"lines": arrays["line_centre"].size, "groups": arrays["group_centre"].size, "peaks": arrays["peak_centre"].size}
        shifted = dict(arrays)
        for key, table in (("group_peak", "peaks"), ("group_absorbed_by", "peaks"), ("peak_group", "groups"),
                           ("peak_split_group", "groups"), ("line_group", "groups")):
            values = arrays[key].astype(np.int64)
            shifted[key] = np.where(values >= 0, values + offsets[table], -1)
        hmdb = np.array(summary["hmdb"], dtype="S16")
        shifted["group_main_hmdb"] = hmdb[arrays["group_main_entry"]] if arrays["group_main_entry"].size else np.empty(0, "S16")
        shifted["line_hmdb"] = hmdb[arrays["line_entry"]] if arrays["line_entry"].size else np.empty(0, "S16")
        for name, values in shifted.items():
            table = {"line": "lines", "group": "groups", "peak": "peaks"}[name.split("_", 1)[0]]
            tables[table].setdefault(name.split("_", 1)[1], []).append(values)
        for table in tables:
            tables[table].setdefault("record", []).append(np.full(counts[table], summary["spectrum_id"], dtype=np.int32))
            offsets[table] += counts[table]
        records.append(summary)
    target = out / "gt_vs_deeppicker.h5"
    partial = target.with_name(target.name + ".partial")
    with h5py.File(partial, "w") as handle:
        handle.attrs["created_at"] = utc_now()
        handle.attrs["settings"] = json.dumps(SETTINGS)
        handle.attrs["peak_categories"] = json.dumps(PEAK_CATEGORIES)
        handle.attrs["group_status"] = json.dumps(GROUP_STATUS)
        handle.attrs["overlap_edges"] = json.dumps(OVERLAP_EDGES)
        for table, columns in tables.items():
            node = handle.create_group(table)
            for name, pieces in columns.items():
                node.create_dataset(name, data=np.concatenate(pieces), compression="gzip", shuffle=True)
        node = handle.create_group("records")
        node.create_dataset("spectrum_id", data=np.array([r["spectrum_id"] for r in records], dtype=np.int32))
        node.create_dataset("in_sample", data=np.array([r["spectrum_id"] in sample for r in records]))
        node.create_dataset("summary", data=np.array([json.dumps(plain({k: v for k, v in r.items() if k != "hmdb"}))
                                                      for r in records], dtype=object), dtype=h5py.string_dtype())
    os.replace(partial, target)
    print(f"measure: {target}: {len(records)} records, {offsets['lines']} lines, {offsets['groups']} groups, "
          f"{offsets['peaks']} peaks")


def stage_screen(out: Path, workers: int) -> int:
    records = deeppicker_records()
    ok = records["spectrum_id"][records["status"] == "ok"].astype(int)
    parts = run_stage(out, "screen", jobs_for(ok, records), workers)
    failed = [s["group"] for s, _ in parts if s is None or s["status"] != "ok"]
    if failed:
        print(f"{len(failed)} records failed: {', '.join(failed[:10])}; run again to retry")
        return 1
    total = int(records["peak_count"].sum())
    names = ("f_unsup", "unsup_norm", "f_gt", "f_bg", "free_f", "free_norm")
    columns = {name: np.full(total, np.nan, dtype=np.float32) for name in names}
    columns |= {name: np.zeros(total, dtype=bool) for name in ("absurd", "free_absurd")}
    by_id = {s["spectrum_id"]: (s, arrays) for s, arrays in parts}
    rows = []
    for i, spectrum_id in enumerate(records["spectrum_id"].astype(int)):
        start, count = int(records["peak_start"][i]), int(records["peak_count"][i])
        if spectrum_id in by_id:
            summary, arrays = by_id[spectrum_id]
            for name in columns:
                columns[name][start:start + count] = arrays[name]
            rows.append({"spectrum_id": spectrum_id, "group": records["group"][i], "status": "ok", **summary})
        else:
            rows.append({"spectrum_id": spectrum_id, "group": records["group"][i], "status": records["status"][i]})
    target = out / "peak_flags.h5"
    partial = target.with_name(target.name + ".partial")
    meaning = {
        "f_unsup": "share of the peak's area above the true corrected spectrum (GT + water - baseline)+",
        "unsup_norm": "that unsupported area / (true noise x record line FWHM)",
        "f_gt": "share of the peak's area under the true signal", "f_bg": "share under the background left by the baseline",
        "free_f": "without ground truth: share above the corrected data + 2 x tool noise",
        "free_norm": "that area / (tool noise x median FWHM of the record's peaks)",
        "absurd": "f_unsup >= 0.5 and unsupported area >= area of a 5-noise line of the record's shape",
        "free_absurd": "free_f >= 0.5 and its area >= 5 x tool noise x median unit area of the record's peaks"}
    with h5py.File(partial, "w") as handle:
        handle.attrs["created_at"] = utc_now()
        handle.attrs["rows"] = "one per row of " + str(DEEPPICKER_H5) + " /peaks, same order; zero-height rows NaN/False"
        handle.attrs["settings"] = json.dumps(SETTINGS)
        for name, values in columns.items():
            handle.create_dataset(name, data=values, compression="gzip", shuffle=True)
            handle[name].attrs["meaning"] = meaning[name]
    os.replace(partial, target)
    keys = ("spectrum_id", "group", "status", "peaks_roi", "absurd_roi", "absurd_area_share", "max_unsup_norm",
            "free_absurd_roi", "free_absurd_area_share", "both_absurd_roi", "tool_noise", "noise", "noise_ratio_cut",
            "line_fwhm", "line_shape_source", "phase_tier")
    with open(out / "record_flags.tsv", "w", encoding="utf-8") as handle:
        handle.write("\t".join(keys) + "\n")
        for row in rows:
            handle.write("\t".join("" if row.get(k) is None else (f"{row[k]:.6g}" if isinstance(row.get(k), float) else str(row[k]))
                                   for k in keys) + "\n")
    checks = [s for s, _ in parts]
    print(f"screen: {target} and record_flags.tsv: {len(parts)} records; tsp/factor equal in "
          f"{sum(s['tsp_ppm_equal'] and s['factor_equal'] for s in checks)}; absurd peaks {sum(s['absurd_roi'] for s in checks)}")
    return 0


def sensitivity_record(job: dict, acf: np.ndarray) -> tuple[dict, dict]:
    truth = record_truth(job["spectrum_id"], job["group"], with_lines=True)
    peaks = deeppicker_peaks(deeppicker_rows(job["peak_start"], job["peak_count"]), truth["x"], job["peak_start"])
    found = {}
    for merge in (1 / 3, 1 / 2, 3 / 4):
        groups = make_groups(truth["lines"], truth["x"], truth["fwhm"], merge)
        add_bound(groups, truth["x"], acf, truth["noise"])
        for tolerance in (1 / 3, 1 / 2, 1.0):
            for threshold in (3.0, 5.0, 10.0):
                settings = SETTINGS | {"merge_fwhm": merge, "tolerance_fwhm": tolerance, "measurable_snr": threshold}
                result = compare(truth, groups, peaks, job["tool_noise"], settings)
                summary = record_summary(truth, groups, peaks, result, job["tool_noise"])
                found[f"{merge:.3f}|{tolerance:.3f}|{threshold:g}"] = {
                    k: summary[k] for k in ("groups_roi", "measurable_roi", "peaks_roi", "paired_measurable",
                                            "categories_roi", "status_measurable")}
    return {"settings": found}, {}


def stage_sensitivity(out: Path, workers: int) -> int:
    selection = json.loads((out / "selection.json").read_text())
    ids = [int(i) for i in selection["drawn_order"][:200]]
    parts = run_stage(out, "sensitivity", jobs_for(ids, deeppicker_records(), load_acf(out)), workers)
    failed = [s["group"] for s, _ in parts if s is None or s["status"] != "ok"]
    if failed:
        print(f"{len(failed)} records failed; run again to retry")
        return 1
    combos = {}
    for summary, _ in parts:
        for key, row in summary["settings"].items():
            total = combos.setdefault(key, {"groups_roi": 0, "measurable_roi": 0, "peaks_roi": 0, "paired_measurable": 0,
                                            "categories_roi": {}, "status_measurable": {}})
            for k in ("groups_roi", "measurable_roi", "peaks_roi", "paired_measurable"):
                total[k] += row[k]
            for k in ("categories_roi", "status_measurable"):
                for name, value in row[k].items():
                    total[k][name] = total[k].get(name, 0) + value
    table = []
    for key, total in combos.items():
        merge, tolerance, threshold = (float(v) for v in key.split("|"))
        cats = total["categories_roi"]
        table.append({"merge_fwhm": merge, "tolerance_fwhm": tolerance, "measurable_snr": threshold, **total,
                      "recall": total["paired_measurable"] / max(total["measurable_roi"], 1),
                      "precision": (cats.get("matched", 0) + cats.get("matched_unmeasurable", 0)) / max(total["peaks_roi"], 1)})
    write_json(out / "sensitivity.json", {"created_at": utc_now(), "records": ids, "table": table})
    print(f"sensitivity: {len(table)} settings on {len(ids)} records")
    return 0


# ---- self-check ---------------------------------------------------------------------------------

def synthetic_peaks(truth: dict, centres, areas, heights_scale=None) -> dict:
    """Peaks of the record's own line shape with given centres and areas, as DeepPicker would list them."""
    centres = np.asarray(centres, dtype=float)
    heights = np.asarray(areas, dtype=float) / truth["unit_area"]
    if heights_scale is not None:
        heights = heights * np.asarray(heights_scale, dtype=float)
    count = centres.size
    peaks = {"row": np.full(count, -1, dtype=np.int64), "centre": centres, "height": heights,
             "sigma": np.full(count, truth["line_sigma"]), "gamma": np.full(count, truth["line_gamma"]),
             "fwhm": np.full(count, truth["fwhm"]), "in_roi": (centres >= ROI[0]) & (centres <= ROI[1]),
             "background": np.zeros(count, dtype=np.int8), "rounds": np.zeros(count, dtype=np.int16),
             "confidence": np.ones(count, dtype=np.float32), "integral": np.full(count, np.nan)}
    return with_profiles(peaks, truth["x"], truth["step"])


def self_check_record(job: dict, acf: np.ndarray, rng: np.random.Generator) -> dict:
    truth = record_truth(job["spectrum_id"], job["group"], with_lines=True)
    groups = make_groups(truth["lines"], truth["x"], truth["fwhm"], SETTINGS["merge_fwhm"])
    add_bound(groups, truth["x"], acf, truth["noise"])
    fwhm, noise = truth["fwhm"], truth["noise"]
    centres, areas = groups["centre"].copy(), groups["area"].copy()
    out = {"spectrum_id": job["spectrum_id"]}

    perfect = compare(truth, groups, synthetic_peaks(truth, centres, areas), job["tool_noise"])
    in_roi = groups["in_roi"]
    measurable = perfect["measurable"] & in_roi
    out["perfect"] = {
        "groups_roi": int(in_roi.sum()), "measurable_roi": int(measurable.sum()),
        "recall": float((perfect["group_peak"][measurable] >= 0).mean()),
        "all_groups_paired": bool((perfect["group_peak"] >= 0).all()),
        "precision": float(np.isin(perfect["category"], (0, 1)).mean()),
        "max_abs_dppm": float(np.nanmax(np.abs(perfect["errors"]["dppm"]))),
        "max_abs_area_ratio_minus_1": float(np.nanmax(np.abs(perfect["errors"]["area_ratio"] - 1))),
        "absurd": int(perfect["flags"]["absurd"].sum()),
        "max_f_unsup": float(perfect["support"]["f_unsup"].max())}

    # Injected errors on chosen measurable groups, each far from any other group.
    gaps = nearest_distance(centres)
    single = (measurable & (groups["n_lines"] == 1) & (gaps > 2.5 * fwhm) & (groups["snr_eff"] >= 20) & ~groups["phased"]
              & ~perfect["on_flank"])
    chosen = rng.permutation(np.flatnonzero(single))
    removed, split, raised = chosen[:10], chosen[10:15], chosen[15:20]
    out["candidates"] = int(single.sum())
    keep = np.ones(centres.size, dtype=bool)
    keep[removed] = False
    keep[split] = False
    new_c = [centres[keep]]
    new_a = [areas[keep]]
    scale = [np.where(np.isin(np.flatnonzero(keep), raised), 3.0, 1.0)]
    for g in split:
        new_c.append(centres[g] + np.array([-0.1, 0.1]) * fwhm)
        new_a.append(np.full(2, areas[g] / 2))
        scale.append(np.ones(2))
    # Spurious peaks where the true corrected spectrum stays under one noise over +-3 FWHM and no group lies within 5 FWHM.
    x = truth["x"]
    quiet = np.flatnonzero((x >= ROI[0]) & (x <= ROI[1]))
    window = int(round(3 * fwhm / truth["step"]))
    calm = np.convolve((np.abs(truth["true"]) < noise).astype(int), np.ones(2 * window + 1, dtype=int), mode="same") == 2 * window + 1
    spots = [i for i in quiet[::window] if calm[i] and np.min(np.abs(centres - x[i])) > 5 * fwhm]
    spots = rng.permutation(spots)[:10]
    new_c.append(x[spots] if len(spots) else np.empty(0))
    new_a.append(np.full(len(spots), 20 * noise * truth["unit_area"]))
    scale.append(np.ones(len(spots)))
    peaks = synthetic_peaks(truth, np.concatenate(new_c), np.concatenate(new_a), np.concatenate(scale))
    injected = compare(truth, groups, peaks, job["tool_noise"])
    status, category = injected["status"], injected["category"]
    kept_groups = np.flatnonzero(keep)
    raised_peaks = np.flatnonzero(np.isin(kept_groups, raised))
    n_keep = int(keep.sum())
    split_peaks = np.arange(n_keep, n_keep + 2 * len(split))
    spurious_peaks = np.arange(n_keep + 2 * len(split), peaks["centre"].size)
    untouched = np.setdiff1d(np.arange(peaks["centre"].size), np.concatenate([raised_peaks, split_peaks, spurious_peaks]))
    out["injected"] = {
        "removed": len(removed), "removed_found_missing_no_cause": int((status[removed] == 4).sum()),
        "removed_status": [GROUP_STATUS[s] for s in status[removed]],
        "split": len(split), "split_peaks_one_paired_one_split": int(sum(
            sorted(category[split_peaks[2 * i:2 * i + 2]].tolist()) == [0, 2] for i in range(len(split)))),
        "raised": len(raised), "raised_paired_and_absurd": int((injected["flags"]["absurd"][raised_peaks]
                                                               & (category[raised_peaks] == 0)).sum()),
        "raised_area_ratio": injected["errors"]["area_ratio"][raised_peaks],
        "raised_f_unsup": injected["support"]["f_unsup"][raised_peaks],
        "raised_f_bg": injected["support"]["f_bg"][raised_peaks], "raised_centre": peaks["centre"][raised_peaks],
        "raised_category": [PEAK_CATEGORIES[k] for k in category[raised_peaks]],
        "spurious": len(spots), "spurious_unsupported_and_absurd": int(((category[spurious_peaks] == 5)
                                                                       & injected["flags"]["absurd"][spurious_peaks]).sum()),
        "untouched_absurd": int(injected["flags"]["absurd"][untouched].sum()),
        "other_groups_paired": bool((injected["group_peak"][np.setdiff1d(np.arange(centres.size), np.concatenate([removed, split]))] >= 0).all()),
    }

    # Absorbed: a measurable group within (merge, 1] FWHM of a neighbour loses its peak; the neighbour's peak takes both areas.
    pairs = [(g, g + 1) for g in range(centres.size - 1)
             if 0.5 * fwhm < centres[g + 1] - centres[g] <= fwhm and measurable[g] and measurable[g + 1]]
    absorbed = []
    for big, small in [(p if areas[p[0]] >= areas[p[1]] else p[::-1]) for p in rng.permutation(pairs)[:5]]:
        c = centres.copy()
        a = areas.copy()
        c[big] = (areas[big] * centres[big] + areas[small] * centres[small]) / (areas[big] + areas[small])
        a[big] = areas[big] + areas[small]
        use = np.arange(centres.size) != small
        result = compare(truth, groups, synthetic_peaks(truth, c[use], a[use]), job["tool_noise"])
        absorbed.append({"status": GROUP_STATUS[result["status"][small]], "cover": float(result["cover"][small]),
                         "separation_fwhm": float(abs(centres[big] - centres[small]) / fwhm),
                         "area_small_over_big": float(areas[small] / areas[big])})
    out["absorbed"] = absorbed
    return out


def monte_carlo_bound(out: Path, acf: np.ndarray, rng: np.random.Generator) -> list:
    """Least-squares fits of synthetic profiles in the real noise against the bound."""
    with np.load(out / "noise_residuals.npz") as saved:
        residuals = saved["residuals"]          # in units of each record's configured noise
    length = 400
    segments = np.concatenate([r[:r.size // length * length].reshape(-1, length) for r in residuals])
    level = float(segments.std())
    step = 0.00040001
    x = np.arange(length) * step
    gamma, sigma = 0.0011086, 0.00041740    # the record 8182 pair (CSF_B_6)
    fwhm = voigt_fwhm(sigma, gamma)
    centre = x[length // 2] + 0.3 * step

    def complex_voigt(x0, c):
        scale = sigma * np.sqrt(2)
        return wofz(((x0 - c) + 1j * gamma) / scale) / np.real(wofz(1j * gamma / scale))

    setups = {
        "single line, 8 noise": [(8.0, centre, 0.0)],
        "pair 0.7 FWHM apart, 8 and 4 noise": [(8.0, centre, 0.0), (4.0, centre + 0.7 * fwhm, 0.0)],
        "line with 20 degrees of phase, 8 noise": [(8.0, centre, 20.0)],
    }
    found = []
    for label, lines in setups.items():
        def model(params):
            y = np.zeros(length)
            for (height, c, phase), (amp, shift) in zip(lines, params.reshape(-1, 2)):
                y += amp * height * np.real(np.exp(1j * np.radians(phase)) * complex_voigt(x, c + shift))
            return y
        truth_params = np.tile([1.0, 0.0], len(lines))
        profiles = []
        for height, c, phase in lines:
            profiles.append((0, height * np.real(np.exp(1j * np.radians(phase)) * complex_voigt(x, c))))
        bound = ls_bound(x, profiles, acf, level)
        estimates = []
        for noise in segments:
            y = model(truth_params) + noise
            fit = least_squares(lambda p: model(p) - y, truth_params, x_scale=np.tile([0.1, fwhm / 10], len(lines)),
                                method="lm")
            estimates.append(fit.x)
        estimates = np.array(estimates)
        # The strict bound for comparison: Fisher information J' S^-1 J with the same covariance.
        jac = np.column_stack([c for _, v in profiles for c in (v, -np.gradient(v, x))])
        lags = acf.size - 1
        cov = np.zeros((length, length))
        for k in range(-lags, lags + 1):
            cov += np.diag(np.full(length - abs(k), acf[abs(k)]), k)
        crb = np.linalg.inv(jac.T @ np.linalg.solve(cov * level ** 2, jac))
        found.append({"setup": label, "fits": int(segments.shape[0]), "noise_level_used": level,
                      "sd_amplitude_strict_crb": np.sqrt(np.diag(crb)[0::2]),
                      "sd_amplitude_empirical": estimates[:, 0::2].std(axis=0), "sd_amplitude_bound": 1 / bound["snr_eff"],
                      "sd_shift_empirical": estimates[:, 1::2].std(axis=0), "sd_shift_bound": bound["sd_shift"],
                      "ratio_amplitude": estimates[:, 0::2].std(axis=0) * bound["snr_eff"],
                      "ratio_shift": estimates[:, 1::2].std(axis=0) / bound["sd_shift"],
                      "white_noise_sd_amplitude": 1 / ls_bound(x, profiles, np.array([1.0]), level)["snr_eff"]})
        print(f"monte carlo {label}: amplitude sd ratio {found[-1]['ratio_amplitude']}, shift sd ratio {found[-1]['ratio_shift']}")
    return found


def stage_self_check(out: Path) -> int:
    acf = load_acf(out)
    records = deeppicker_records()
    rng = np.random.default_rng(20261016)
    report = {"created_at": utc_now(), "records": [], "monte_carlo": None}
    for job in jobs_for(DEVELOPMENT[:3], records):
        report["records"].append(self_check_record(job, acf, rng))
        print(f"self-check {job['group']}: {json.dumps(plain(report['records'][-1]['perfect']))}")
        print(f"   injected: {json.dumps(plain({k: v for k, v in report['records'][-1]['injected'].items() if k != 'raised_area_ratio'}))}")
        print(f"   absorbed: {json.dumps(plain(report['records'][-1]['absorbed']))}")
    report["monte_carlo"] = monte_carlo_bound(out, acf, rng)
    write_json(out / "self_check.json", report)
    return 0


# ---- summary and report -------------------------------------------------------------------------

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
ORDINAL = ("#86b6ef", "#3987e5", "#1c5cab", "#0d366b")      # one hue, light to dark (validated, ordinal)
CATEGORY_ORDER = ("matched", "split", "on_gt", "on_background", "unsupported", "matched_unmeasurable")
STATUS_ORDER = GROUP_STATUS
LABEL = {
    "matched": "para z mierzalną grupą", "matched_unmeasurable": "para z grupą niemierzalną",
    "split": "rozbicie grupy", "on_gt": "na sygnale GT bez pary", "on_background": "na resztce tła",
    "unsupported": "bez wsparcia", "absorbed": "wchłonięta przez pik-sąsiada", "below_threshold": "pod progiem DP",
    "stronger_neighbour": "silniejszy sąsiad lub zbocze", "no_cause": "bez przyczyny",
}
OVERLAP_LABEL = ("izolowane (< 1,25)", "umiarkowane (1,25–2)", "silne (2–5)", "skrajne (> 5)")
SNR_EDGES = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100, 300, 1e3, 1e4, 1e5])
TOP_SNR = 1e5                      # larger values are counted in the last bin


def compact(values) -> list:
    """Five significant digits are plenty to draw; the exact numbers are in the files."""
    return [float(f"{v:.5g}") if np.isfinite(v) else None for v in np.asarray(values, dtype=float).ravel()]


def rgba(colour: str, alpha: float) -> str:
    return f"rgba({int(colour[1:3], 16)},{int(colour[3:5], 16)},{int(colour[5:7], 16)},{alpha})"


def layout(title: str, xtitle: str, ytitle: str, height: int = 360, xlog=False, ylog=False, **extra) -> dict:
    def axis(text, log):
        return {"title": {"text": text, "font": {"size": 12, "color": INK2}}, "type": "log" if log else "linear",
                "gridcolor": GRID, "linecolor": AXIS, "zeroline": False, "ticks": "outside", "tickcolor": AXIS,
                "tickfont": {"size": 11, "color": INK2}, "automargin": True}
    found = {"title": {"text": title, "font": {"size": 14, "color": INK}, "x": 0, "xanchor": "left"},
             "paper_bgcolor": SURFACE, "plot_bgcolor": SURFACE, "height": height,
             "font": {"family": "system-ui, -apple-system, Segoe UI, sans-serif", "color": INK},
             "margin": {"l": 64, "r": 20, "t": 44, "b": 48}, "xaxis": axis(xtitle, xlog), "yaxis": axis(ytitle, ylog),
             "legend": {"orientation": "h", "x": 0, "y": -0.24, "yanchor": "top", "font": {"size": 11, "color": INK2}},
             "hovermode": "x unified", "barcornerradius": 4, "bargap": 0.25}
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(found.get(key), dict):
            found[key] = {**found[key], **value}
        else:
            found[key] = value
    return found


def line(name, x, y, colour, unit="", markers=True, width=2, **extra) -> dict:
    trace = {"type": "scatter", "mode": "lines+markers" if markers else "lines", "name": name,
             "x": compact(x), "y": compact(y), "line": {"color": colour, "width": width},
             "hovertemplate": f"%{{y:.3~g}}{unit}<extra>{name}</extra>"}
    if markers:
        trace["marker"] = {"size": 8, "color": colour, "line": {"color": SURFACE, "width": 2}}
    trace.update(extra)
    return trace


def band(name, x, low, high, colour) -> list:
    common = {"type": "scatter", "mode": "lines", "x": compact(x), "hoverinfo": "skip",
              "line": {"width": 0, "color": colour}, "legendgroup": name}
    return [{**common, "y": compact(low), "showlegend": False, "name": name},
            {**common, "y": compact(high), "fill": "tonexty", "fillcolor": rgba(colour, 0.16), "name": name}]


def step_histogram(name, counts, edges, colour, total=None) -> dict:
    """Counts on given bin edges drawn as a step line, as a share of all values."""
    counts = np.asarray(counts, dtype=float)
    share = counts / (total if total else max(counts.sum(), 1))
    return {"type": "scatter", "mode": "lines", "name": name, "x": compact(np.repeat(np.asarray(edges, dtype=float), 2)[1:-1]),
            "y": compact(np.repeat(share, 2)), "line": {"color": colour, "width": 2},
            "hovertemplate": "%{x:.3~g}: %{y:.2%}<extra>" + name + "</extra>"}


def rate_bins(values, hit, edges):
    idx = np.digitize(np.minimum(values, edges[-1] * 0.9999), edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        rows.append({"low": float(edges[b]), "high": float(edges[b + 1]), "n": n,
                     "rate": float(hit[m].mean()) if n else np.nan})
    return rows


def percentile_bins(values, data, edges, q=(5, 25, 50, 75, 95)):
    idx = np.digitize(np.minimum(values, edges[-1] * 0.9999), edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        m = (idx == b) & np.isfinite(data)
        rows.append({"low": float(edges[b]), "high": float(edges[b + 1]), "n": int(m.sum()),
                     **{f"p{k}": (float(np.percentile(data[m], k)) if m.sum() >= 20 else np.nan) for k in q}})
    return rows


def centres_of(rows):
    return np.array([np.sqrt(r["low"] * r["high"]) for r in rows])


def auc(score, label):
    """Area under the ROC curve: the chance that a random positive outranks a random negative (ties count half)."""
    score, label = np.asarray(score, dtype=float), np.asarray(label, dtype=bool)
    keep = np.isfinite(score)
    score, label = score[keep], label[keep]
    positives, negatives = int(label.sum()), int((~label).sum())
    if positives == 0 or negatives == 0:
        return np.nan
    from scipy.stats import rankdata
    ranks = rankdata(score)
    return float((ranks[label].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def roc_points(score, label, thresholds):
    score, label = np.asarray(score, dtype=float), np.asarray(label, dtype=bool)
    pos, neg = max(label.sum(), 1), max((~label).sum(), 1)
    return [{"threshold": float(t), "tpr": float((label & (score >= t)).sum() / pos),
             "fpr": float((~label & (score >= t)).sum() / neg), "flagged": int((score >= t).sum())} for t in thresholds]


def load_measure(out: Path) -> dict:
    with h5py.File(out / "gt_vs_deeppicker.h5", "r") as handle:
        found = {table: {k: handle[f"{table}/{k}"][:] for k in handle[table]} for table in ("lines", "groups", "peaks")}
        found["records"] = [json.loads(s) for s in handle["records/summary"].asstr()[:]]
        found["in_sample"] = handle["records/in_sample"][:]
    by_id = {r["spectrum_id"]: r for r in found["records"]}
    for table in ("lines", "groups", "peaks"):
        rec = found[table]["record"]
        for key in ("noise", "tool_noise", "line_fwhm"):
            lookup = {i: by_id[i][key] for i in by_id}
            found[table][key] = np.array([lookup[r] for r in rec]) if rec.size else np.empty(0)
    found["sample_ids"] = np.array([r["spectrum_id"] for r, s in zip(found["records"], found["in_sample"]) if s])
    return found


def summarize(out: Path) -> dict:
    """Every number of the report, from the measure (sample), the screen (all records) and the checks."""
    m = load_measure(out)
    L, G, P = m["lines"], m["groups"], m["peaks"]
    sample = m["sample_ids"]
    gs, ps, ls = np.isin(G["record"], sample) & G["in_roi"], np.isin(P["record"], sample) & P["in_roi"], \
        np.isin(L["record"], sample) & L["in_roi"]
    meas = gs & G["measurable"]
    paired = G["peak"] >= 0
    absorbed = G["status"] == 1
    records = [r for r, s in zip(m["records"], m["in_sample"]) if s]
    s = {"records": len(records)}

    def per_record(key):
        values = np.array([r[key] for r in records], dtype=float)
        return {"median": float(np.median(values)), "p5": float(np.percentile(values, 5)),
                "p95": float(np.percentile(values, 95)), "total": float(values.sum())}

    s["counts"] = {k: per_record(k) for k in ("lines_roi", "groups_roi", "groups_multi_roi", "measurable_roi", "peaks_roi")}
    s["recall"] = float((meas & paired).sum() / meas.sum())
    s["recall_with_absorbed"] = float((meas & (paired | absorbed)).sum() / meas.sum())
    s["area_recall"] = float(G["area"][meas & paired].sum() / G["area"][meas].sum())
    s["area_recall_all_groups"] = float(G["area"][gs & paired].sum() / G["area"][gs].sum())
    category = P["category"]
    s["precision"] = float(np.isin(category[ps], (0, 1)).mean())
    s["metabolite_share"] = float(np.isin(category[ps], (0, 1, 2, 3)).mean())
    s["record_recall"] = per_record("recall")
    s["record_precision"] = per_record("precision")
    s["categories"] = {name: int((category[ps] == PEAK_CATEGORIES.index(name)).sum()) for name in CATEGORY_ORDER}
    s["status"] = {name: int((G["status"][meas] == k).sum()) for k, name in enumerate(GROUP_STATUS)}
    s["missed_on_flank"] = int((meas & ~paired & G["on_flank"]).sum())
    s["missed_covered_far"] = int((meas & G["covered_far"]).sum())
    s["missed_below_flag"] = int((meas & ~paired & G["below_threshold"]).sum())

    # Recall against the bound's SNR, by overlap class, and against the plain height in two noises.
    snr, hit, hit_a = G["snr_eff"], paired, paired | absorbed
    s["recall_by_snr"] = {"all": rate_bins(snr[gs], hit[gs], SNR_EDGES),
                          "all_with_absorbed": rate_bins(snr[gs], hit_a[gs], SNR_EDGES),
                          **{OVERLAP_LABEL[k]: rate_bins(snr[gs & (G["overlap_class"] == k)], hit[gs & (G["overlap_class"] == k)], SNR_EDGES)
                             for k in range(4)}}
    s["recall_by_overlap"] = {OVERLAP_LABEL[k]: {"n": int((meas & (G["overlap_class"] == k)).sum()),
                                                 "recall": float(paired[meas & (G["overlap_class"] == k)].mean()),
                                                 "recall_with_absorbed": float(hit_a[meas & (G["overlap_class"] == k)].mean())}
                              for k in range(4)}
    s["recall_multi_line"] = {"single": float(paired[meas & (G["n_lines"] == 1)].mean()),
                              "multi": float(paired[meas & (G["n_lines"] >= 2)].mean())}
    height_noise = G["height"] / G["noise"]
    height_tool = G["height"] / G["tool_noise"]
    s["recall_by_height_noise"] = rate_bins(height_noise[gs], hit[gs], SNR_EDGES)
    s["recall_by_height_tool"] = rate_bins(height_tool[gs], hit[gs], SNR_EDGES)
    tool_over_noise = np.array([r["tool_noise"] / r["noise"] for r in records])
    s["tool_noise_over_true"] = {"median": float(np.median(tool_over_noise)), "p5": float(np.percentile(tool_over_noise, 5)),
                                 "p95": float(np.percentile(tool_over_noise, 95)), "max": float(tool_over_noise.max())}
    s["dp_threshold_in_true_noise"] = float(SETTINGS["pick_scale"] * np.median(tool_over_noise))
    s["measurable_snr_vs_height"] = float(np.median((snr / height_noise)[gs & (G["overlap_class"] == 0) & (G["n_lines"] == 1)]))

    # Categories along the axis and reasons by SNR.
    ppm_edges = np.round(np.arange(0.5, 4.21, 0.25), 2)
    ppm_edges[-1] = 4.2
    idx = np.digitize(P["centre"], ppm_edges) - 1
    s["categories_by_ppm"] = [{"low": float(ppm_edges[b]), "high": float(ppm_edges[b + 1]),
                               **{name: int((ps & (idx == b) & (category == PEAK_CATEGORIES.index(name))).sum())
                                  for name in CATEGORY_ORDER}} for b in range(len(ppm_edges) - 1)]
    gidx = np.digitize(G["centre"], ppm_edges) - 1
    s["recall_by_ppm"] = [{"low": float(ppm_edges[b]), "high": float(ppm_edges[b + 1]),
                           "n": int((meas & (gidx == b)).sum()),
                           "recall": float(paired[meas & (gidx == b)].mean()) if (meas & (gidx == b)).any() else np.nan,
                           "recall_with_absorbed": float(hit_a[meas & (gidx == b)].mean()) if (meas & (gidx == b)).any() else np.nan}
                          for b in range(len(ppm_edges) - 1)]
    reason_edges = np.array([5, 10, 20, 50, 100, 1000, TOP_SNR])
    ridx = np.digitize(np.minimum(snr, TOP_SNR * 0.9999), reason_edges) - 1
    s["status_by_snr"] = [{"low": float(reason_edges[b]), "high": float(reason_edges[b + 1]),
                           **{name: int((meas & (ridx == b) & (G["status"] == k)).sum()) for k, name in enumerate(GROUP_STATUS)}}
                          for b in range(len(reason_edges) - 1)]

    # Errors of the pairs with a measurable group.
    pair = ps & (category == 0)
    psnr = np.full(P["centre"].size, np.nan)
    psnr[P["group"] >= 0] = G["snr_eff"][P["group"][P["group"] >= 0]]
    pg = np.where(P["group"] >= 0, P["group"], 0)
    clean = pair & (G["overlap_class"][pg] == 0) & (G["n_lines"][pg] == 1) & ~G["phased"][pg]
    phased = pair & G["phased"][pg]
    err_edges = np.array([5, 10, 20, 50, 100, 300, 1e3, 1e4, TOP_SNR])
    s["errors"] = {}
    for key, values in (("dppm_mppm", P["dppm"] * 1e3), ("abs_z_shift", np.abs(P["z_shift"])), ("area_ratio", P["area_ratio"]),
                        ("area_ratio_absorbed", P["area_ratio_absorbed"]), ("fwhm_ratio_record", P["fwhm_ratio_record"]),
                        ("height_ratio", P["height_ratio"])):
        s["errors"][key] = {"all": percentile_bins(psnr[pair], values[pair], err_edges),
                            "clean": percentile_bins(psnr[clean], values[clean], err_edges),
                            "phased": percentile_bins(psnr[phased], values[phased], err_edges),
                            "overall": {f"p{k}": float(np.nanpercentile(values[pair], k)) for k in (1, 5, 25, 50, 75, 95, 99)},
                            "overall_clean": {f"p{k}": float(np.nanpercentile(values[clean], k)) for k in (1, 5, 25, 50, 75, 95, 99)}}
    s["pairs"] = {"all": int(pair.sum()), "clean": int(clean.sum()), "phased": int(phased.sum())}
    ratio = P["area_ratio_absorbed"]
    s["area_overshoot"] = {"share_over_2": float((ratio[pair] > 2).mean()), "share_over_3": float((ratio[pair] > 3).mean()),
                           "share_under_half": float((ratio[pair] < 0.5).mean()),
                           "over_2_median_fwhm_ratio": float(np.median(P["fwhm_ratio_record"][pair & (ratio > 2)])),
                           "over_2_rounds_at_limit": float((P["rounds"][pair & (ratio > 2)] >= 50).mean()),
                           "over_2_f_gt": float(np.median(P["f_gt"][pair & (ratio > 2)])),
                           "over_2_f_bg": float(np.median(P["f_bg"][pair & (ratio > 2)])),
                           "by_snr": rate_bins(psnr[pair], ratio[pair] > 2, err_edges)}
    clean_strong = clean & (psnr >= 50)
    by_id = {r["spectrum_id"]: r for r in m["records"]}
    gamma_rec = np.array([by_id[r]["line_gamma"] for r in P["record"]])
    sigma_rec = np.array([by_id[r]["line_sigma"] for r in P["record"]])
    s["shape"] = {"n": int(clean_strong.sum()),
                  "gamma_ratio": {f"p{k}": float(np.percentile(P["gamma"][clean_strong] / gamma_rec[clean_strong], k)) for k in (5, 25, 50, 75, 95)},
                  "sigma_minus_true_mppm": {f"p{k}": float(np.percentile((P["sigma"][clean_strong] - sigma_rec[clean_strong]) * 1e3, k)) for k in (5, 25, 50, 75, 95)},
                  "fwhm_ratio": {f"p{k}": float(np.percentile(P["fwhm_ratio_record"][clean_strong], k)) for k in (5, 25, 50, 75, 95)}}

    # Distributions GT and DP side by side.
    s["distributions"] = {
        "height_over_noise": {"edges": np.logspace(-1, 7, 49)},
        "area_over_noise_fwhm": {"edges": np.logspace(-1, 7, 49)},
        "fwhm_over_record": {"edges": np.logspace(np.log10(0.3), np.log10(30), 41)},
        "nearest_over_record_fwhm": {"edges": np.logspace(-2, 2, 41)},
    }
    dist = s["distributions"]
    dist["height_over_noise"]["gt_groups"] = np.histogram(G["height"][gs] / G["noise"][gs], dist["height_over_noise"]["edges"])[0]
    dist["height_over_noise"]["gt_lines"] = np.histogram(L["height"][ls] / L["noise"][ls], dist["height_over_noise"]["edges"])[0]
    dist["height_over_noise"]["dp_peaks"] = np.histogram(P["height"][ps] / P["noise"][ps], dist["height_over_noise"]["edges"])[0]
    unit = G["noise"] * G["line_fwhm"]
    dist["area_over_noise_fwhm"]["gt_groups"] = np.histogram(G["area"][gs] / unit[gs], dist["area_over_noise_fwhm"]["edges"])[0]
    dist["area_over_noise_fwhm"]["gt_lines"] = np.histogram(L["area"][ls] / (L["noise"][ls] * L["line_fwhm"][ls]), dist["area_over_noise_fwhm"]["edges"])[0]
    dist["area_over_noise_fwhm"]["dp_peaks"] = np.histogram(P["area"][ps] / (P["noise"][ps] * P["line_fwhm"][ps]), dist["area_over_noise_fwhm"]["edges"])[0]
    dist["fwhm_over_record"]["gt_groups"] = np.histogram(G["width"][gs] / G["line_fwhm"][gs], dist["fwhm_over_record"]["edges"])[0]
    dist["fwhm_over_record"]["dp_peaks"] = np.histogram(P["fwhm_ratio_record"][ps], dist["fwhm_over_record"]["edges"])[0]
    dist["nearest_over_record_fwhm"]["gt_lines"] = np.histogram(L["nearest"][ls] / L["line_fwhm"][ls], dist["nearest_over_record_fwhm"]["edges"])[0]
    dist["nearest_over_record_fwhm"]["gt_groups"] = np.histogram(G["nearest"][gs] / G["line_fwhm"][gs], dist["nearest_over_record_fwhm"]["edges"])[0]
    dist["nearest_over_record_fwhm"]["dp_peaks"] = np.histogram(P["nearest"][ps] / P["line_fwhm"][ps], dist["nearest_over_record_fwhm"]["edges"])[0]
    density_edges = np.round(np.arange(0.5, 4.2001, 0.05), 3)
    dist["density_ppm"] = {"edges": density_edges,
                           "gt_lines": np.histogram(L["centre"][ls], density_edges)[0] / len(records),
                           "gt_measurable_groups": np.histogram(G["centre"][meas], density_edges)[0] / len(records),
                           "dp_peaks": np.histogram(P["centre"][ps], density_edges)[0] / len(records),
                           "dp_metabolite": np.histogram(P["centre"][ps & np.isin(category, (0, 1, 2, 3))], density_edges)[0] / len(records)}
    gaps_dp = P["nearest"][ps] / P["line_fwhm"][ps]
    gaps_gt = G["nearest"][gs] / G["line_fwhm"][gs]
    s["spacing"] = {"dp_below_half_fwhm": float((gaps_dp < 0.5).mean()), "dp_below_one_fwhm": float((gaps_dp < 1).mean()),
                    "gt_groups_below_one_fwhm": float((gaps_gt < 1).mean()),
                    "gt_lines_below_half_fwhm": float((L["nearest"][ls] / L["line_fwhm"][ls] < 0.5).mean())}

    # DeepPicker's own columns as predictors of its errors (sample).
    non_metabolite = np.isin(category[ps], (4, 5))
    second = np.isin(category[ps], (2, 3, 4, 5))
    fwhm_dev = np.abs(np.log(P["fwhm_ratio_record"][ps]))
    over2 = (ratio > 2)[ps] & (category[ps] == 0)
    predictors = {"1 - confidence": 1 - P["confidence"][ps].astype(float), "BACKGROUND = 1": P["background"][ps].astype(float),
                  "rounds = 50": (P["rounds"][ps] >= 50).astype(float), "|ln(FWHM / line FWHM)|": fwhm_dev}
    s["predictors"] = {name: {"non_metabolite": auc(score, non_metabolite), "not_a_paired_peak": auc(score, second),
                              "area_over_2_among_pairs": auc(score[category[ps] == 0], over2[category[ps] == 0])}
                       for name, score in predictors.items()}
    s["predictor_rates"] = {name: {"share_flagged": float((score > 0.5 if name != "|ln(FWHM / line FWHM)|" else score > np.log(1.5)).mean())}
                            for name, score in predictors.items()}
    s["background_flag"] = {"on_background_flagged": float(P["background"][ps & (category == 4)].mean()),
                            "matched_flagged": float(P["background"][ps & (category == 0)].mean())}

    # Absurd peaks: the sample's view and the screen of every record.
    absurd = P["absurd"] & ps
    s["absurd_sample"] = {"peaks": int(absurd.sum()), "records": int(np.unique(P["record"][absurd]).size),
                          "blowups": int((absurd & (P["height"] / P["noise"] > 1e4)).sum()),
                          "categories": {name: int((absurd & (category == PEAK_CATEGORIES.index(name))).sum()) for name in CATEGORY_ORDER},
                          "free_flagged": int((P["free_absurd"] & ps).sum()), "both": int((P["free_absurd"] & absurd).sum())}
    s["screen"] = summarize_screen(out)
    s["checks"] = json.loads((out / "checks.json").read_text())
    s["self_check"] = json.loads((out / "self_check.json").read_text())
    noise = json.loads((out / "noise_psd.json").read_text())
    s["noise"] = {k: noise[k] for k in ("acf", "variance_vs_configured", "psd_band_0.04_0.06_mean", "psd_min",
                                        "psd_min_frequency", "psd_below_0.005_mean", "kernel_spectrum_min")}
    s["noise"]["welch"] = {"f": noise["welch_frequency_cycles_per_point"], "psd": noise["welch_psd_relative_to_white"]}
    sens = out / "sensitivity.json"
    s["sensitivity"] = json.loads(sens.read_text())["table"] if sens.exists() else []
    s["trial"] = [{k: by_id[i][k] for k in ("spectrum_id", "lines_roi", "groups_roi", "measurable_roi", "peaks_roi", "recall",
                                            "recall_with_absorbed", "area_recall", "precision", "categories_roi",
                                            "status_measurable", "absurd_roi", "tool_noise", "noise", "line_fwhm")}
                  for i in TRIAL if i in by_id]
    s["by_line_shape"] = []
    for source in sorted({r["line_shape_source"] for r in records}):
        ids = [r["spectrum_id"] for r in records if r["line_shape_source"] == source]
        gm, pm = meas & np.isin(G["record"], ids), ps & np.isin(P["record"], ids)
        s["by_line_shape"].append({"source": source, "records": len(ids), "line_fwhm_mppm": float(np.median([r["line_fwhm"] for r in records if r["line_shape_source"] == source]) * 1e3),
                                   "recall": float(paired[gm].mean()), "precision": float(np.isin(category[pm], (0, 1)).mean()),
                                   "split": float((category[pm] == 2).mean()), "on_background": float((category[pm] == 4).mean()),
                                   "median_fwhm_ratio_pairs": float(np.median(P["fwhm_ratio_record"][pm & (category == 0)]))})
    s["by_phase"] = []
    for tier in ("none", "very_mild", "mild", "normal", "strong"):
        ids = [r["spectrum_id"] for r in records if r["phase_tier"] == tier]
        if not ids:
            continue
        gm, pm = meas & np.isin(G["record"], ids), ps & np.isin(P["record"], ids)
        s["by_phase"].append({"tier": tier, "records": len(ids), "recall": float(paired[gm].mean()),
                              "precision": float(np.isin(category[pm], (0, 1)).mean()), "split": float((category[pm] == 2).mean()),
                              "area_over_2": float((ratio[pm & (category == 0)] > 2).mean())})
    s["by_tool_noise"] = []
    for low, high in ((0, 1.0), (1.0, 1.25), (1.25, 1.5), (1.5, 2.0), (2.0, 10)):
        ids = [r["spectrum_id"] for r in records if low <= r["tool_noise"] / r["noise"] < high]
        if not ids:
            continue
        gm = meas & np.isin(G["record"], ids)
        s["by_tool_noise"].append({"low": low, "high": high, "records": len(ids), "recall": float(paired[gm].mean()),
                                   "below_threshold": float((G["status"][gm] == 2).mean())})
    return s


def summarize_screen(out: Path) -> dict:
    rows = []
    with open(out / "record_flags.tsv", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        for text in handle:
            rows.append(dict(zip(header, text.rstrip("\n").split("\t"))))
    ok = [r for r in rows if r["status"] == "ok"]
    counts = np.array([int(r["absurd_roi"]) for r in ok])
    free = np.array([int(r["free_absurd_roi"]) for r in ok])
    with h5py.File(out / "peak_flags.h5", "r") as flags, h5py.File(DEEPPICKER_H5, "r") as peaks:
        in_roi = peaks["peaks/in_roi"][:] & ~peaks["peaks/zero_height"][:]
        height = peaks["peaks/height"][:]
        record = peaks["peaks/spectrum_id"][:]
        absurd, free_absurd = flags["absurd"][:], flags["free_absurd"][:]
        f_unsup, free_f, free_norm, unsup_norm = (flags[k][:] for k in ("f_unsup", "free_f", "free_norm", "unsup_norm"))
    noise = {int(r["spectrum_id"]): float(r["noise"]) for r in ok}
    sel = in_roi & np.isfinite(f_unsup)
    peak_noise = np.array([noise.get(int(i), np.nan) for i in record[sel]])
    h_over = height[sel] / peak_noise
    lab, fr = absurd[sel], free_absurd[sel]
    hist_edges = np.linspace(0, 1, 21)
    found = {
        "records": len(ok), "peaks_roi": int(sel.sum()), "absurd_peaks": int(lab.sum()),
        "records_with_absurd": int((counts > 0).sum()), "records_with_3_absurd": int((counts >= 3).sum()),
        "blowup_peaks": int((lab & (h_over > 1e4)).sum()),
        "records_with_blowup": int(np.unique(record[sel][lab & (h_over > 1e4)]).size),
        "max_height_over_noise": float(np.nanmax(h_over)),
        "free_flagged": int(fr.sum()), "free_and_absurd": int((fr & lab).sum()),
        "free_precision": float((fr & lab).sum() / max(fr.sum(), 1)), "free_recall": float((fr & lab).sum() / max(lab.sum(), 1)),
        "free_recall_blowups": float((fr & lab & (h_over > 1e4)).sum() / max((lab & (h_over > 1e4)).sum(), 1)),
        "records_free_flagged": int((free > 0).sum()),
        "f_unsup_hist": {"edges": hist_edges, "all": np.histogram(f_unsup[sel], hist_edges)[0]},
        "auc_free_f": auc(free_f[sel], lab), "auc_free_norm": auc(free_norm[sel], lab),
        "roc_free_norm": roc_points(np.where(free_f[sel] >= 0.5, free_norm[sel], 0.0), lab, [0.5, 1, 2, 5, 10, 20, 50, 100, 1e3, 1e5]),
        "absurd_list": [],
    }
    order = np.argsort(-np.where(lab, unsup_norm[sel], -np.inf))
    rows_sel = np.flatnonzero(sel)
    for k in order[:60]:
        if not lab[k]:
            break
        found["absurd_list"].append({"row": int(rows_sel[k]), "spectrum_id": int(record[sel][k]), "height_over_noise": float(h_over[k]),
                                     "unsup_norm": float(unsup_norm[sel][k]), "f_unsup": float(f_unsup[sel][k]),
                                     "free": bool(fr[k])})
    rng = np.random.default_rng(7)
    rest = np.flatnonzero(lab)
    found["absurd_random"] = [{"row": int(rows_sel[k]), "spectrum_id": int(record[sel][k]), "height_over_noise": float(h_over[k]),
                               "f_unsup": float(f_unsup[sel][k])} for k in rng.permutation(rest)[:12]]
    return found


def fmt(value, digits=3) -> str:
    """A number for the page, Polish style: comma decimals, thin spaces between thousands."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "–"
    if isinstance(value, (int, np.integer)) or (isinstance(value, float) and value.is_integer() and abs(value) >= 1000):
        return f"{int(value):,}".replace(",", " ")
    text = f"{value:.{digits}g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        text = f"{mantissa}·10<sup>{int(exponent)}</sup>"
    return text.replace(".", ",")


def pct(value, digits=1) -> str:
    return "–" if value is None or not np.isfinite(value) else f"{100 * value:.{digits}f}%".replace(".", ",")


def table_html(headers, rows, caption="") -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f"<table>{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def figure_html(key: str, fig: dict) -> str:
    data = json.dumps(plain(fig), ensure_ascii=False).replace("</", "<\\/")
    return (f"<div id='fig-{key}' class='lazy-fig' data-key='{key}' style='width:100%;height:{fig['layout']['height']}px'></div>"
            f"<script type='application/json' id='json-{key}'>{data}</script>")


def recall_figure(s: dict) -> dict:
    traces = []
    rows = s["recall_by_snr"]["all"]
    x = centres_of(rows)
    for k in range(4):
        r = s["recall_by_snr"][OVERLAP_LABEL[k]]
        keep = [i for i, row in enumerate(r) if row["n"] >= 50]
        traces.append(line(f"nakładanie {OVERLAP_LABEL[k]}", x[keep], [r[i]["rate"] for i in keep], ORDINAL[k],
                           customdata=[r[i]["n"] for i in keep],
                           hovertemplate="%{y:.1%} (n = %{customdata})<extra>" + OVERLAP_LABEL[k] + "</extra>"))
    keep = [i for i, row in enumerate(rows) if row["n"] >= 50]
    traces.append(line("wszystkie grupy, z wchłoniętymi", x[keep], [s["recall_by_snr"]["all_with_absorbed"][i]["rate"] for i in keep],
                       SERIES[1], customdata=[rows[i]["n"] for i in keep],
                       hovertemplate="%{y:.1%} (n = %{customdata})<extra>z wchłoniętymi</extra>"))
    lay = layout("Czułość według dokładności, z jaką da się zmierzyć grupę", "SNR_eff (pole / jego odchylenie w dopasowaniu LS)",
                 "udział grup z parą", height=420, xlog=True, yaxis={"range": [0, 1.02], "tickformat": ".0%"},
                 shapes=[{"type": "line", "x0": SETTINGS["measurable_snr"], "x1": SETTINGS["measurable_snr"], "y0": 0, "y1": 1,
                          "yref": "paper", "line": {"color": MUTED, "width": 1}}],
                 annotations=[{"x": np.log10(SETTINGS["measurable_snr"]), "y": 1.0, "yref": "paper", "text": "próg mierzalności",
                               "showarrow": False, "xanchor": "left", "font": {"size": 11, "color": INK2}}])
    return {"data": traces, "layout": lay}


def height_recall_figure(s: dict) -> dict:
    a, b = s["recall_by_height_noise"], s["recall_by_height_tool"]
    keep_a = [i for i, r in enumerate(a) if r["n"] >= 50]
    keep_b = [i for i, r in enumerate(b) if r["n"] >= 50]
    traces = [line("wysokość / prawdziwy szum", centres_of(a)[keep_a], [a[i]["rate"] for i in keep_a], SERIES[0],
                   customdata=[a[i]["n"] for i in keep_a], hovertemplate="%{y:.1%} (n = %{customdata})<extra>prawdziwy szum</extra>"),
              line("wysokość / szum według DP", centres_of(b)[keep_b], [b[i]["rate"] for i in keep_b], SERIES[1],
                   customdata=[b[i]["n"] for i in keep_b], hovertemplate="%{y:.1%} (n = %{customdata})<extra>szum DP</extra>")]
    lay = layout("Czułość według wysokości grupy", "wysokość grupy / szum", "udział grup z parą", height=380, xlog=True,
                 yaxis={"range": [0, 1.02], "tickformat": ".0%"},
                 shapes=[{"type": "line", "x0": SETTINGS["pick_scale"], "x1": SETTINGS["pick_scale"], "y0": 0, "y1": 1, "yref": "paper",
                          "line": {"color": MUTED, "width": 1}}],
                 annotations=[{"x": np.log10(SETTINGS["pick_scale"]), "y": 0.02, "yref": "paper", "text": "próg DP: 5,5 × szum DP",
                               "showarrow": False, "xanchor": "left", "font": {"size": 11, "color": INK2}}])
    return {"data": traces, "layout": lay}


def stacked_figure(title, xlabels, series, order, colours, xtitle, height=380) -> dict:
    totals = np.array([sum(row[name] for name in order) for row in series], dtype=float)
    traces = []
    for name, colour in zip(order, colours):
        values = np.array([row[name] for row in series], dtype=float)
        traces.append({"type": "bar", "name": LABEL.get(name, name), "x": xlabels, "y": plain(values / np.maximum(totals, 1)),
                       "customdata": plain(values), "marker": {"color": colour, "line": {"color": SURFACE, "width": 2}},
                       "hovertemplate": "%{y:.1%} (%{customdata:,})<extra>" + LABEL.get(name, name) + "</extra>"})
    return {"data": traces, "layout": layout(title, xtitle, "udział", height=height, barmode="stack", xaxis={"type": "category"},
                                             yaxis={"tickformat": ".0%", "range": [0, 1]}, hovermode="closest")}


def error_figure(title, rows_all, rows_clean, ytitle, ylog=False, reference=None, height=380, yrange=None) -> dict:
    traces = []
    for rows, name, colour in ((rows_all, "wszystkie pary", SERIES[0]), (rows_clean, "izolowane pojedyncze linie bez fazy", SERIES[1])):
        keep = [i for i, r in enumerate(rows) if np.isfinite(r["p50"])]
        x = centres_of(rows)[keep]
        traces += band(f"{name}: 5.–95. percentyl", x, [rows[i]["p5"] for i in keep], [rows[i]["p95"] for i in keep], colour)
        traces.append(line(f"{name}: mediana", x, [rows[i]["p50"] for i in keep], colour,
                           customdata=[[rows[i]["p25"], rows[i]["p75"], rows[i]["n"]] for i in keep],
                           hovertemplate="mediana %{y:.3~g}, kwartyle %{customdata[0]:.3~g}–%{customdata[1]:.3~g}, n = %{customdata[2]}<extra>"
                                         + name + "</extra>"))
    lay = layout(title, "SNR_eff grupy", ytitle, height=height, xlog=True, ylog=ylog,
                 **({"yaxis": {"range": yrange}} if yrange is not None else {}))
    if reference is not None:
        lay["shapes"] = [{"type": "line", "x0": 0, "x1": 1, "xref": "paper", "y0": reference, "y1": reference,
                          "line": {"color": MUTED, "width": 1}}]
    return {"data": traces, "layout": lay}


def distribution_figure(title, edges, series, xtitle, height=360, xlog=True) -> dict:
    traces = [step_histogram(name, counts, edges, colour) for name, counts, colour in series]
    return {"data": traces, "layout": layout(title, xtitle, "udział", height=height, xlog=xlog, yaxis={"tickformat": ".1%"},
                                             hovermode="closest")}


def window_figure(key: str, records: dict, acf: np.ndarray, spectrum_id: int, centre: float, half: float, title: str) -> tuple[dict, dict]:
    """A zoom on one place of one record: data after the baseline, the truth, every GT line and every DP peak by category."""
    job = jobs_for([spectrum_id], records)[0]
    truth = record_truth(spectrum_id, job["group"], with_lines=True)
    groups = make_groups(truth["lines"], truth["x"], truth["fwhm"], SETTINGS["merge_fwhm"])
    add_bound(groups, truth["x"], acf, truth["noise"])
    peaks = deeppicker_peaks(deeppicker_rows(job["peak_start"], job["peak_count"]), truth["x"], job["peak_start"])
    result = compare(truth, groups, peaks, job["tool_noise"])
    x, step = truth["x"], truth["step"]
    lo, hi = np.searchsorted(x, [centre - half, centre + half])
    xs = x[lo:hi]
    near = (centre - half - 2 * truth["fwhm"], centre + half + 2 * truth["fwhm"])

    def pieces(name, starts, values, centres, colour, width, hover=True):
        """Profiles centred near the window, each cut to the window; the page rebuilds x from the grid segments."""
        segments, ys = [], [np.empty(0)]
        for a, v, c in zip(starts, values, centres):
            a, b = int(a), int(a) + v.size
            if not near[0] <= c <= near[1] or b <= lo or a >= hi:
                continue
            s0, s1 = max(a, lo), min(b, hi)
            segments.append([s0 - lo, s1 - s0])
            ys += [v[s0 - a:s1 - a], [np.nan]]
        if not segments:
            return None
        y = np.concatenate(ys)
        trace = {"type": "scatter", "mode": "lines", "name": f"{name} ({len(segments)})", "y": compact(y),
                 "meta": {"segments": segments, "x0": float(xs[0]), "dx": step}, "line": {"color": colour, "width": width}}
        trace.update({"hovertemplate": "%{y:.4~g}<extra>" + name + "</extra>"} if hover else {"hoverinfo": "skip"})
        return trace, float(np.nanmax(y))

    lines = truth["lines"]
    traces = [{"type": "scatter", "mode": "lines", "name": label, "x0": float(xs[0]), "dx": step, "y": compact(values[lo:hi]),
               "line": {"color": colour, "width": 1.5}, "hovertemplate": "%{y:.4~g}<extra>" + label + "</extra>"}
              for label, values, colour in (("dane po korekcie bazy", truth["corrected"], MUTED),
                                            ("prawda po korekcie: GT + resztka tła", truth["true"], INK))]
    found = pieces("linie GT", lines["a"], [line_values(lines, i) for i in range(lines["centre"].size)], lines["centre"],
                   SERIES[6], 1, hover=False)
    if found:
        traces.append(found[0])
    shown_top = max(np.nanmax(truth["true"][lo:hi]), np.nanmax(truth["corrected"][lo:hi]))
    shown_low = min(np.nanmin(truth["true"][lo:hi]), np.nanmin(truth["corrected"][lo:hi]))
    tallest = 0.0
    for name, colour in zip(CATEGORY_ORDER, SERIES):
        idx = np.flatnonzero(result["category"] == PEAK_CATEGORIES.index(name))
        found = pieces(f"DP: {LABEL[name]}", peaks["a"][idx], [peaks["profiles"][j] for j in idx], peaks["centre"][idx], colour, 2)
        if found:
            traces.append(found[0])
            tallest = max(tallest, found[1])
    top = shown_top + 0.25 * (shown_top - shown_low)
    note = f" Najwyższy pik DP w oknie: {fmt(tallest / truth['noise'], 3)} σ, poza skalą." if tallest > 1.5 * top else ""
    lay = layout(title + note, "ppm względem TSP", "wysokość (TSP = 1 000 000)", height=420,
                 xaxis={"range": [float(xs[-1]), float(xs[0])]}, yaxis={"range": [shown_low - 0.05 * (shown_top - shown_low), top]},
                 hovermode="closest",
                 shapes=[{"type": "line", "x0": centre, "x1": centre, "y0": 0, "y1": 1, "yref": "paper",
                          "line": {"color": MUTED, "width": 1}}],
                 annotations=[{"x": centre, "y": 1, "yref": "paper", "text": "tu", "showarrow": False, "xanchor": "left",
                               "yanchor": "top", "font": {"size": 11, "color": INK2}}])
    lay["title"]["font"]["size"] = 12
    info = {"spectrum_id": spectrum_id, "centre": centre, "line_fwhm_mppm": truth["fwhm"] * 1e3}
    return {"data": traces, "layout": lay}, info


def gallery(out: Path, s: dict, acf: np.ndarray) -> list:
    """Worst absurd peaks of all records, a few random ones, the largest area overshoots and strong misses of the sample."""
    records = deeppicker_records()
    m = load_measure(out)
    P, G = m["peaks"], m["groups"]
    sample = m["sample_ids"]
    with h5py.File(DEEPPICKER_H5, "r") as handle:
        dp = {k: handle["peaks/" + k][:] for k in ("ppm", "height", "fwhm_ppm", "spectrum_id")}
    chosen, seen = [], set()
    for item in s["screen"]["absurd_list"]:
        if item["spectrum_id"] in seen:
            continue
        seen.add(item["spectrum_id"])
        row = item["row"]
        chosen.append(("absurd", item["spectrum_id"], float(dp["ppm"][row]), max(4 * float(dp["fwhm_ppm"][row]), 0.012),
                       f"Absurd (najwyższe pole bez wsparcia): rekord {item['spectrum_id']}, {dp['ppm'][row]:.4f} ppm, "
                       f"wysokość piku {fmt(item['height_over_noise'], 3)} σ, część bez wsparcia {pct(item['f_unsup'], 0)}."))
        if len(chosen) == 6:
            break
    for item in s["screen"]["absurd_random"]:
        if item["spectrum_id"] in seen or len(chosen) >= 10:
            continue
        seen.add(item["spectrum_id"])
        row = item["row"]
        chosen.append(("absurd", item["spectrum_id"], float(dp["ppm"][row]), max(4 * float(dp["fwhm_ppm"][row]), 0.012),
                       f"Absurd (losowo wybrany): rekord {item['spectrum_id']}, {dp['ppm'][row]:.4f} ppm, wysokość piku "
                       f"{fmt(item['height_over_noise'], 3)} σ, część bez wsparcia {pct(item['f_unsup'], 0)}."))
    ps = np.isin(P["record"], sample) & P["in_roi"] & (P["category"] == 0) & ~P["absurd"]
    strong_enough = P["area"] >= 20 * P["noise"] * P["line_fwhm"]
    order = np.argsort(-np.where(ps & strong_enough, P["area_ratio_absorbed"], -np.inf))
    taken = 0
    for j in order:
        if taken == 6 or not np.isfinite(P["area_ratio_absorbed"][j]):
            break
        if P["record"][j] in seen:
            continue
        seen.add(int(P["record"][j]))
        taken += 1
        chosen.append(("overshoot", int(P["record"][j]), float(P["centre"][j]), max(4 * float(P["fwhm"][j]), 0.012),
                       f"Przestrzelenie pola: rekord {P['record'][j]}, {P['centre'][j]:.4f} ppm, pole piku "
                       f"{fmt(P['area_ratio_absorbed'][j], 3)} × pola GT, które reprezentuje, FWHM {fmt(P['fwhm_ratio_record'][j], 3)} × linii."))
    gs = np.isin(G["record"], sample) & G["in_roi"] & G["measurable"] & (G["status"] == 4)
    order = np.argsort(-np.where(gs, G["snr_eff"], -np.inf))
    taken = 0
    for g in order:
        if taken == 4 or not gs[g]:
            break
        if G["record"][g] in seen:
            continue
        seen.add(int(G["record"][g]))
        taken += 1
        chosen.append(("missed", int(G["record"][g]), float(G["centre"][g]), 0.012,
                       f"Silna grupa pominięta bez przyczyny: rekord {G['record'][g]}, {G['centre'][g]:.4f} ppm, "
                       f"SNR_eff {fmt(G['snr_eff'][g], 3)}, {G['n_lines'][g]} lin."))
    for spectrum_id in TRIAL:
        gm = (G["record"] == spectrum_id) & G["in_roi"] & G["measurable"] & (G["peak"] < 0)
        if not gm.any():
            continue
        centres = G["centre"][gm]
        counts = [(np.abs(centres - c) < 0.01).sum() for c in centres]
        c = float(centres[int(np.argmax(counts))])
        chosen.append(("trial", spectrum_id, c, 0.015, f"Rekord {spectrum_id} z próby dopasowania: miejsce z największą liczbą "
                                                      f"pominiętych mierzalnych grup ({max(counts)} w ±10 mppm)."))
    figures = []
    for number, (kind, spectrum_id, centre, half, title) in enumerate(chosen):
        fig, info = window_figure(f"w{number}", records, acf, spectrum_id, centre, min(half, 0.03), title)
        figures.append({"kind": kind, "key": f"w{number}", "figure": fig, "info": info, "title": title})
        print(f"gallery {number + 1}/{len(chosen)}: {kind} {spectrum_id} {centre:.4f}")
    return figures


def write_report(out: Path) -> int:
    from plotly.offline import get_plotlyjs
    from csf_fit_trial import DRAW_SCRIPT

    s = summarize(out)
    acf = load_acf(out)
    windows = gallery(out, s, acf)
    write_json(out / "summary.json", s)
    run = {"created_at": utc_now(), **environment(), "settings": SETTINGS, "dataset": str(DATASET),
           "deeppicker": str(DEEPPICKER_H5), "deeppicker_manifest_created_at": json.loads(
               (DEEPPICKER_DIR / "csf_c3_deeppicker_arpls_L0.1.h5.manifest.json").read_text())["created_at"],
           "deeppicker_sha256": sha256(DEEPPICKER_H5), "selection": json.loads((out / "selection.json").read_text())["rule"],
           "stages": "--select, --noise, --check, --self-check, --measure, --screen, --sensitivity, --report"}
    write_json(out / "run.json", run)

    style = ("html{color-scheme:light;background:#f9f9f7}body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;"
             "margin:0 auto;max-width:1180px;padding:24px 16px;color:#0b0b0b;background:#f9f9f7;line-height:1.45}"
             "h1{font-size:22px}h2{font-size:18px;margin-top:40px;border-top:1px solid #e1e0d9;padding-top:18px}"
             "h3{font-size:15px;margin-top:22px}p,li{font-size:14px}.small{font-size:13px;color:#52514e}"
             "table{border-collapse:collapse;margin:8px 0 16px;font-size:13px;font-variant-numeric:tabular-nums;background:#fcfcfb}"
             "caption{text-align:left;font-size:13px;color:#52514e;padding:4px 0}"
             "td,th{border:1px solid #e1e0d9;padding:4px 8px;text-align:right;vertical-align:top}"
             "th{background:#f0efec;font-weight:600}td:first-child,th:first-child{text-align:left}"
             ".fig{background:#fcfcfb;border:1px solid rgba(11,11,11,0.10);border-radius:8px;padding:8px;margin:12px 0}"
             "code{background:#f0efec;padding:1px 4px;border-radius:3px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}"
             "@media(max-width:900px){.grid{grid-template-columns:1fr}}")
    c, st, scr = s["categories"], s["status"], s["screen"]
    total_peaks = sum(c.values())
    measurable = sum(st.values())
    parts = [f"<!doctype html><html lang='pl'><head><meta charset='utf-8'><meta name='color-scheme' content='light'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>GT a DeepPicker, csf_c3</title>"
             f"<style>{style}</style><script>{get_plotlyjs()}</script></head><body>",
             "<h1>csf_c3: linie GT a piki DeepPickera (arPLS, L = 0,1 ppm)</h1>",
             f"<p class='small'>Wygenerowano {html.escape(run['created_at'])}, skrypt <code>scripts/csf_gt_vs_deeppicker.py</code> "
             f"(commit {html.escape(run['script_commit'][:7])}{', zmiany niezatwierdzone' if run['script_dirty'] else ''}). Idea, decyzje "
             "i opis metody: <code>docs/csf_c3_gt_vs_deeppicker.md</code>. Próba: 1 000 rekordów <code>ok</code> wylosowanych przed "
             "porównaniem; wskaźnik absurdu policzony na wszystkich 12 432 rekordach <code>ok</code>. Wszystko w skali próby "
             "dopasowania (oś względem TSP, TSP = 1 000 000), statystyki w 0,5–4,2 ppm.</p>",
             "<h3>Jak czytać</h3><ul class='small'>"
             "<li><b>Grupa</b> to linie GT bliższe niż pół FWHM linii rekordu, scalone w jeden pik rozdzielalny. "
             "<b>SNR_eff</b> grupy to jej pole podzielone przez odchylenie, z jakim wyznaczyłoby je idealne dopasowanie najmniejszych "
             "kwadratów: znany kształt, wszyscy sąsiedzi, prawdziwy (częściowo wygładzony) szum. Grupa jest <b>mierzalna</b>, gdy "
             "SNR_eff ≥ 5, czyli pole wychodzi z błędem do 20%.</li>"
             "<li><b>Para</b>: pik DP i grupa w odległości do ½ FWHM grupy, wybrane 1:1 tak, by łączne wspólne pole profili było "
             "największe. <b>Czułość</b> to udział mierzalnych grup z parą, <b>precyzja</b> to udział pików DP z parą.</li>"
             "<li><b>Część bez wsparcia</b> piku DP to ta część jego profilu, która wystaje ponad prawdziwe widmo po korekcie bazy "
             "(GT + resztka tła). Pik jest <b>absurdalny</b>, gdy to co najmniej połowa jego pola i nie mniej niż pole linii o "
             "wysokości 5σ.</li>"
             "<li>Wykresy: kliknięcie w legendzie ukrywa serię, przeciągnięcie powiększa, dwuklik wraca. Obok każdego wykresu jest "
             "tabela z liczbami. Wykresy rysują się po przewinięciu.</li></ul>"]

    counts = s["counts"]
    parts.append("<h2>1. Najważniejsze liczby</h2>")
    parts.append(table_html(["wielkość (próba 1 000 rekordów, 0,5–4,2 ppm)", "wartość"], [
        ["linie GT na rekord (mediana, 5.–95. percentyl)", f"{fmt(counts['lines_roi']['median'])} ({fmt(counts['lines_roi']['p5'])}–{fmt(counts['lines_roi']['p95'])})"],
        ["grupy GT na rekord", f"{fmt(counts['groups_roi']['median'])} ({fmt(counts['groups_roi']['p5'])}–{fmt(counts['groups_roi']['p95'])})"],
        ["w tym grupy z co najmniej 2 liniami", f"{fmt(counts['groups_multi_roi']['median'])} na rekord"],
        ["mierzalne grupy na rekord", f"{fmt(counts['measurable_roi']['median'])} ({fmt(counts['measurable_roi']['p5'])}–{fmt(counts['measurable_roi']['p95'])})"],
        ["piki DP na rekord (bez wierszy zerowych)", f"{fmt(counts['peaks_roi']['median'])} ({fmt(counts['peaks_roi']['p5'])}–{fmt(counts['peaks_roi']['p95'])})"],
        ["czułość 1:1 (wszystkie mierzalne grupy razem)", pct(s["recall"])],
        ["czułość z grupami wchłoniętymi przez pik-sąsiada", pct(s["recall_with_absorbed"])],
        ["pole mierzalnych grup z parą / pole wszystkich mierzalnych", pct(s["area_recall"])],
        ["precyzja: piki DP z parą", pct(s["precision"])],
        ["piki DP, których pole pochodzi z sygnału metabolitów (pary, rozbicia, na GT)", pct(s["metabolite_share"])],
        ["czułość rekordu: mediana (5.–95. percentyl)", f"{pct(s['record_recall']['median'])} ({pct(s['record_recall']['p5'])}–{pct(s['record_recall']['p95'])})"],
        ["absurdalne piki we wszystkich 12 432 rekordach", f"{fmt(scr['absurd_peaks'])} w {fmt(scr['records_with_absurd'])} rekordach ({pct(scr['records_with_absurd'] / scr['records'])})"],
        ["w tym eksplozje (wysokość > 10⁴ σ)", f"{fmt(scr['blowup_peaks'])} w {fmt(scr['records_with_blowup'])} rekordach, najwyższa {fmt(scr['max_height_over_noise'])} σ"],
        ["pary z polem piku > 2× pola GT, które reprezentuje", pct(s["area_overshoot"]["share_over_2"])],
    ]))

    parts.append("<h2>2. Czułość</h2><p>Czułość rośnie z SNR_eff i spada z nakładaniem. Klasa nakładania to wzrost odchylenia pola grupy "
                 "przez sąsiadów przy białym szumie, czyli miara samej geometrii. Grupy poniżej progu mierzalności (szara linia) nie wchodzą "
                 "do mianownika czułości, ale są na wykresie, żeby było widać przejście.</p>")
    parts.append("<div class='fig'>" + figure_html("recall", recall_figure(s)))
    rows = []
    for i, r in enumerate(s["recall_by_snr"]["all"]):
        rows.append([f"{fmt(r['low'])}–{fmt(r['high'])}", fmt(r["n"]), pct(r["rate"]), pct(s["recall_by_snr"]["all_with_absorbed"][i]["rate"])]
                    + [pct(s["recall_by_snr"][OVERLAP_LABEL[k]][i]["rate"]) for k in range(4)])
    parts.append(table_html(["SNR_eff", "grupy", "czułość", "z wchłoniętymi", *[f"nakładanie {lab}" for lab in OVERLAP_LABEL]], rows) + "</div>")
    parts.append(table_html(["klasa nakładania (mierzalne grupy)", "grupy", "czułość", "z wchłoniętymi"],
                            [[k, fmt(v["n"]), pct(v["recall"]), pct(v["recall_with_absorbed"])] for k, v in s["recall_by_overlap"].items()]
                            + [["grupy z 1 linią / z ≥ 2 liniami", "", f"{pct(s['recall_multi_line']['single'])} / {pct(s['recall_multi_line']['multi'])}", ""]]))
    tn = s["tool_noise_over_true"]
    parts.append(f"<p>DeepPicker wybiera piki wyższe niż 5,5 × jego oszacowanie szumu. To oszacowanie wynosi w medianie {fmt(tn['median'])} "
                 f"prawdziwego szumu (5.–95. percentyl {fmt(tn['p5'])}–{fmt(tn['p95'])}, najwyżej {fmt(tn['max'])}), więc w jednostkach "
                 f"prawdziwego szumu próg leży zwykle przy {fmt(s['dp_threshold_in_true_noise'])}σ i przesuwa się z rekordem. Dla izolowanej "
                 f"pojedynczej linii SNR_eff ≈ {fmt(s['measurable_snr_vs_height'])} × wysokość/σ, czyli próg mierzalności 5 odpowiada "
                 f"wysokości ok. {fmt(5 / s['measurable_snr_vs_height'])}σ.</p>")
    parts.append("<div class='fig'>" + figure_html("height", height_recall_figure(s)) + "</div>")
    parts.append(table_html(["szum DP / prawdziwy", "rekordy", "czułość", "pominięte pod progiem DP"],
                            [[f"{fmt(r['low'])}–{fmt(r['high'])}", fmt(r["records"]), pct(r["recall"]), pct(r["below_threshold"])] for r in s["by_tool_noise"]]))

    parts.append("<h2>3. Co dzieje się z pikami DP i z pominiętymi grupami</h2>")
    parts.append(table_html(["kategoria piku DP (0,5–4,2 ppm)", "piki", "udział"],
                            [[LABEL[k], fmt(v), pct(v / total_peaks)] for k, v in c.items()]))
    parts.append(table_html(["mierzalna grupa", "grupy", "udział"],
                            [[LABEL.get(k, "para z pikiem DP") if k != "matched" else "ma parę", fmt(v), pct(v / measurable)] for k, v in st.items()]
                            + [["pominięte i leżące na zboczu innych linii (znacznik)", fmt(s["missed_on_flank"]), pct(s["missed_on_flank"] / measurable)],
                               ["pokryte ogonem dalekiego piku DP (znacznik)", fmt(s["missed_covered_far"]), pct(s["missed_covered_far"] / measurable)]]))
    labels = [f"{r['low']:.2f}–{r['high']:.2f}".replace(".", ",") for r in s["categories_by_ppm"]]
    parts.append("<div class='fig'>" + figure_html("cats", stacked_figure("Kategorie pików DP wzdłuż osi", labels, s["categories_by_ppm"],
                                                                          CATEGORY_ORDER, SERIES, "ppm względem TSP")))
    parts.append(table_html(["ppm", *[LABEL[k] for k in CATEGORY_ORDER], "czułość", "z wchłoniętymi"],
                            [[lab, *[fmt(r[k]) for k in CATEGORY_ORDER], pct(q["recall"]), pct(q["recall_with_absorbed"])]
                             for lab, r, q in zip(labels, s["categories_by_ppm"], s["recall_by_ppm"])]) + "</div>")
    slabels = [f"{fmt(r['low'])}–{fmt(r['high'])}" for r in s["status_by_snr"]]
    parts.append("<div class='fig'>" + figure_html("status", stacked_figure("Mierzalne grupy według SNR_eff: para albo przyczyna braku",
                                                                            slabels, s["status_by_snr"], GROUP_STATUS,
                                                                            ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"), "SNR_eff")))
    parts.append(table_html(["SNR_eff", "ma parę", *[LABEL[k] for k in GROUP_STATUS[1:]]],
                            [[lab, *[fmt(r[k]) for k in GROUP_STATUS]] for lab, r in zip(slabels, s["status_by_snr"])]) + "</div>")

    e = s["errors"]
    parts.append("<h2>4. Błędy par</h2><p>Pary z mierzalną grupą. Linia: mediana, pas: 5.–95. percentyl. „Izolowane pojedyncze linie "
                 "bez fazy” to grupy z jedną linią, bez fazy i bez nakładania; tam kształt DP może trafić idealnie.</p>")
    parts.append("<div class='grid'><div class='fig'>" + figure_html("dppm", error_figure("Błąd położenia", e["dppm_mppm"]["all"], e["dppm_mppm"]["clean"],
                                                                                         "pik DP − środek grupy (mppm)", reference=0.0,
                                                                                         yrange=[-1, 1])) + "</div>")
    parts.append("<div class='fig'>" + figure_html("area", error_figure("Stosunek pól", e["area_ratio"]["all"], e["area_ratio"]["clean"],
                                                                        "pole piku DP / pole grupy", ylog=True, reference=1.0,
                                                                        yrange=[-1, 1])) + "</div>")
    parts.append("<div class='fig'>" + figure_html("fwhm", error_figure("Szerokość", e["fwhm_ratio_record"]["all"], e["fwhm_ratio_record"]["clean"],
                                                                        "FWHM piku DP / FWHM linii rekordu", ylog=True, reference=1.0,
                                                                        yrange=[np.log10(0.5), 1])) + "</div>")
    parts.append("<div class='fig'>" + figure_html("z", error_figure("Błąd położenia w jednostkach granicy LS", e["abs_z_shift"]["all"],
                                                                     e["abs_z_shift"]["clean"], "|błąd| / odchylenie z granicy", ylog=True,
                                                                     reference=1.0)) + "</div></div>")
    rows = []
    for key, name in (("dppm_mppm", "błąd położenia (mppm)"), ("abs_z_shift", "|błąd położenia| / granica"), ("area_ratio", "pole DP / pole grupy"),
                      ("area_ratio_absorbed", "pole DP / pole grupy z wchłoniętymi"), ("fwhm_ratio_record", "FWHM DP / FWHM linii"),
                      ("height_ratio", "wysokość DP / wysokość grupy")):
        for subset, label in (("overall", "wszystkie pary"), ("overall_clean", "izolowane pojedyncze")):
            q = e[key][subset]
            rows.append([f"{name}, {label}", *[fmt(q[f'p{k}']) for k in (1, 5, 25, 50, 75, 95, 99)]])
    parts.append(table_html(["wielkość", "1.", "5.", "25.", "mediana", "75.", "95.", "99."], rows,
                            f"Percentyle; par wszystkich {fmt(s['pairs']['all'])}, izolowanych pojedynczych {fmt(s['pairs']['clean'])}, z fazą {fmt(s['pairs']['phased'])}."))
    sh = s["shape"]
    parts.append(f"<p>Kształt DP przy silnych (SNR_eff ≥ 50) izolowanych pojedynczych liniach bez fazy ({fmt(sh['n'])} par): FWHM DP / FWHM linii "
                 f"{fmt(sh['fwhm_ratio']['p50'])} (kwartyle {fmt(sh['fwhm_ratio']['p25'])}–{fmt(sh['fwhm_ratio']['p75'])}), γ DP / γ linii "
                 f"{fmt(sh['gamma_ratio']['p50'])} (kwartyle {fmt(sh['gamma_ratio']['p25'])}–{fmt(sh['gamma_ratio']['p75'])}), σ DP − σ linii "
                 f"{fmt(sh['sigma_minus_true_mppm']['p50'])} mppm. Podział na Lorentza i Gaussa jest u DP słabo wyznaczony, FWHM — dobrze.</p>")
    ao = s["area_overshoot"]
    parts.append(f"<p><b>Przestrzelenie pola.</b> {pct(ao['share_over_2'])} par ma pole piku większe niż 2× pola GT, które reprezentuje "
                 f"(razem z grupami wchłoniętymi), {pct(ao['share_over_3'])} większe niż 3×; {pct(ao['share_under_half'])} mniejsze niż połowa. "
                 f"Piki z polem > 2× są szerokie (FWHM w medianie {fmt(ao['over_2_median_fwhm_ratio'])} × linii), w {pct(ao['over_2_rounds_at_limit'])} "
                 f"kończą na limicie 50 rund, a ich pole leży w medianie w {pct(ao['over_2_f_gt'], 0)} pod sygnałem GT i w {pct(ao['over_2_f_bg'], 0)} "
                 "pod resztką tła: zbierają ogony sąsiadów i tło.</p>")

    d = s["distributions"]
    parts.append("<h2>5. Rozkłady GT i DP obok siebie</h2><p>To, co dostaje architektura, wobec tego, co jest w widmie. Udziały są liczone "
                 "w każdej serii osobno.</p><div class='grid'>")
    parts.append("<div class='fig'>" + figure_html("dh", distribution_figure("Wysokość", d["height_over_noise"]["edges"], [
        ("linie GT", d["height_over_noise"]["gt_lines"], SERIES[0]), ("grupy GT", d["height_over_noise"]["gt_groups"], SERIES[1]),
        ("piki DP", d["height_over_noise"]["dp_peaks"], SERIES[2])], "wysokość / prawdziwy szum")) + "</div>")
    parts.append("<div class='fig'>" + figure_html("da", distribution_figure("Pole", d["area_over_noise_fwhm"]["edges"], [
        ("linie GT", d["area_over_noise_fwhm"]["gt_lines"], SERIES[0]), ("grupy GT", d["area_over_noise_fwhm"]["gt_groups"], SERIES[1]),
        ("piki DP", d["area_over_noise_fwhm"]["dp_peaks"], SERIES[2])], "pole / (szum × FWHM linii)")) + "</div>")
    parts.append("<div class='fig'>" + figure_html("dw", distribution_figure("Szerokość", d["fwhm_over_record"]["edges"], [
        ("grupy GT", d["fwhm_over_record"]["gt_groups"], SERIES[1]), ("piki DP", d["fwhm_over_record"]["dp_peaks"], SERIES[2])],
        "FWHM / FWHM linii rekordu")) + "</div>")
    parts.append("<div class='fig'>" + figure_html("dn", distribution_figure("Odstęp od najbliższego sąsiada", d["nearest_over_record_fwhm"]["edges"], [
        ("linie GT", d["nearest_over_record_fwhm"]["gt_lines"], SERIES[0]), ("grupy GT", d["nearest_over_record_fwhm"]["gt_groups"], SERIES[1]),
        ("piki DP", d["nearest_over_record_fwhm"]["dp_peaks"], SERIES[2])], "odstęp / FWHM linii rekordu")) + "</div></div>")
    dens = d["density_ppm"]
    mids = (np.asarray(dens["edges"][:-1]) + np.asarray(dens["edges"][1:])) / 2
    density_fig = {"data": [line("linie GT", mids, dens["gt_lines"], SERIES[0], markers=False),
                            line("mierzalne grupy GT", mids, dens["gt_measurable_groups"], SERIES[1], markers=False),
                            line("piki DP", mids, dens["dp_peaks"], SERIES[2], markers=False),
                            line("piki DP z polem z metabolitów", mids, dens["dp_metabolite"], SERIES[3], markers=False)],
                   "layout": layout("Gęstość wzdłuż osi", "ppm względem TSP", "średnio na rekord w 0,05 ppm", height=380,
                                    xaxis={"range": [4.2, 0.5]})}
    parts.append("<div class='fig'>" + figure_html("dd", density_fig) + "</div>")
    sp = s["spacing"]
    parts.append(table_html(["odstęp do najbliższego sąsiada", "udział"], [
        ["linie GT bliżej niż ½ FWHM (scalone w grupy)", pct(sp["gt_lines_below_half_fwhm"])],
        ["grupy GT bliżej niż 1 FWHM", pct(sp["gt_groups_below_one_fwhm"])],
        ["piki DP bliżej niż ½ FWHM", pct(sp["dp_below_half_fwhm"])], ["piki DP bliżej niż 1 FWHM", pct(sp["dp_below_one_fwhm"])]]))
    parts.append(table_html(["kształt linii (para TSP)", "rekordy", "FWHM linii (mppm)", "czułość", "precyzja", "rozbicia", "na tle", "FWHM par / linii"],
                            [[r["source"], fmt(r["records"]), fmt(r["line_fwhm_mppm"]), pct(r["recall"]), pct(r["precision"]), pct(r["split"]),
                              pct(r["on_background"]), fmt(r["median_fwhm_ratio_pairs"])] for r in s["by_line_shape"]]))
    parts.append(table_html(["faza widma", "rekordy", "czułość", "precyzja", "rozbicia", "pary z polem > 2×"],
                            [[r["tier"], fmt(r["records"]), pct(r["recall"]), pct(r["precision"]), pct(r["split"]), pct(r["area_over_2"])] for r in s["by_phase"]]))

    parts.append("<h2>6. Absurdy i przestrzelenia</h2>")
    parts.append(f"<p>Na wszystkich {fmt(scr['records'])} rekordach <code>ok</code> jest {fmt(scr['absurd_peaks'])} absurdalnych pików w "
                 f"{fmt(scr['records_with_absurd'])} rekordach ({pct(scr['records_with_absurd'] / scr['records'])}); rekordy z co najmniej 3 "
                 f"absurdami: {fmt(scr['records_with_3_absurd'])}. {fmt(scr['blowup_peaks'])} z nich to eksplozje dopasowania: wysokość ponad 10⁴ σ, czyli ponad "
                 f"wszystko w widmie, aż do {fmt(scr['max_height_over_noise'])} σ, w {fmt(scr['records_with_blowup'])} rekordach. Kontrola "
                 "„wartości skończone” w pliku DP ich nie łapie.</p>")
    parts.append(table_html(["wskaźnik bez GT (część piku ponad danymi po korekcie + 2 × szum DP)", "wartość"], [
        ["oznaczonych pików", fmt(scr["free_flagged"])], ["w tym absurdalnych według GT (precyzja)", f"{fmt(scr['free_and_absurd'])} ({pct(scr['free_precision'])})"],
        ["czułość wobec absurdów według GT", pct(scr["free_recall"])], ["czułość wobec eksplozji", pct(scr["free_recall_blowups"])],
        ["AUC udziału ponad danymi wobec absurdu według GT", fmt(scr["auc_free_f"])], ["rekordy z co najmniej jednym oznaczonym pikiem", fmt(scr["records_free_flagged"])]]))
    parts.append(table_html(["próg pola ponad danymi (w szum DP × FWHM)", "oznaczone piki", "czułość", "odsetek fałszywych alarmów"],
                            [[fmt(r["threshold"]), fmt(r["flagged"]), pct(r["tpr"]), pct(r["fpr"], 3)] for r in scr["roc_free_norm"]],
                            "Krzywa ROC wskaźnika bez GT: pole ponad danymi, gdy udział ≥ ½."))
    hist = scr["f_unsup_hist"]
    hist_fig = {"data": [{"type": "bar", "name": "piki DP", "x": plain((np.asarray(hist["edges"][:-1]) + np.asarray(hist["edges"][1:])) / 2),
                          "y": plain(hist["all"]), "marker": {"color": SERIES[0], "line": {"color": SURFACE, "width": 2}},
                          "hovertemplate": "%{x:.3~g}: %{y:,}<extra></extra>"}],
                "layout": layout("Część pola piku DP bez wsparcia (wszystkie rekordy)", "część bez wsparcia", "piki", height=340, ylog=True,
                                 showlegend=False, hovermode="closest")}
    parts.append("<div class='fig'>" + figure_html("hu", hist_fig) + "</div>")
    pr = s["predictors"]
    parts.append(table_html(["kolumna DeepPickera jako wskaźnik błędu (AUC; 0,5 = nic nie mówi)", "pik na tle albo bez wsparcia",
                             "pik bez pary (rozbicie, na GT, tło, bez wsparcia)", "para z polem > 2×"],
                            [[k, fmt(v["non_metabolite"]), fmt(v["not_a_paired_peak"]), fmt(v["area_over_2_among_pairs"])] for k, v in pr.items()]))
    bf = s["background_flag"]
    parts.append(f"<p>Flaga BACKGROUND narzędzia jest ustawiona przy {pct(bf['on_background_flagged'])} pików na resztce tła i przy "
                 f"{pct(bf['matched_flagged'])} par z mierzalną grupą.</p>")
    parts.append("<h3>Galeria</h3><p class='small'>Szara linia: dane po korekcie bazy. Czarna: prawdziwe widmo po korekcie (GT + resztka tła). "
                 "Fioletowe: pojedyncze linie GT. Kolorowe: piki DP według kategorii. Piki wychodzące poza skalę są opisane w tytule.</p>")
    for item in windows:
        parts.append("<div class='fig'>" + figure_html(item["key"], item["figure"]) + "</div>")

    parts.append("<h2>7. Trzy rekordy z próby dopasowania</h2>")
    parts.append(table_html(["rekord", "linie GT", "grupy", "mierzalne", "piki DP", "czułość", "z wchłoniętymi", "pole", "precyzja", "rozbicia", "na tle", "absurdy"],
                            [[fmt(t["spectrum_id"]), fmt(t["lines_roi"]), fmt(t["groups_roi"]), fmt(t["measurable_roi"]), fmt(t["peaks_roi"]),
                              pct(t["recall"]), pct(t["recall_with_absorbed"]), pct(t["area_recall"]), pct(t["precision"]),
                              fmt(t["categories_roi"]["split"]), fmt(t["categories_roi"]["on_background"]), fmt(t["absurd_roi"])] for t in s["trial"]]))
    trial_checks = s["checks"]["trial"]
    parts.append(table_html(["rekord", "maksima składników GT > 20 × szum DP", "z pikiem DP do 2 mppm", "liczby z próby"],
                            [[fmt(t["spectrum_id"]), fmt(t["tool noise"]["maxima"]), fmt(t["tool noise"]["with_peak_within_2_mppm"]), ref]
                             for t, ref in zip(trial_checks, ("321 / 315", "241 / 210", "301 / 292"))]))

    if s["sensitivity"]:
        parts.append("<h2>8. Wrażliwość na umowne progi</h2><p class='small'>200 pierwszych rekordów próby (w kolejności losowania).</p>")
        parts.append(table_html(["scalanie (FWHM)", "tolerancja (FWHM)", "próg SNR_eff", "grupy", "mierzalne", "czułość", "precyzja"],
                                [[fmt(r["merge_fwhm"]), fmt(r["tolerance_fwhm"]), fmt(r["measurable_snr"]), fmt(r["groups_roi"]),
                                  fmt(r["measurable_roi"]), pct(r["recall"]), pct(r["precision"])]
                                 for r in sorted(s["sensitivity"], key=lambda r: (r["measurable_snr"], r["merge_fwhm"], r["tolerance_fwhm"]))]))

    sc = s["self_check"]
    mc = sc["monte_carlo"]
    dev = s["checks"]["development"]
    parts.append("<h2>9. Kontrole</h2>")
    parts.append(table_html(["kontrola", "wynik"], [
        ["baza arPLS równa zapisanej w plikach narzędzi (20 rekordów)", f"{sum(d['baseline_equal'] for d in dev)} / {len(dev)} bit w bit"],
        ["piki z HDF5 równe <code>fitted.tab</code> i <code>recon.json</code>", f"{sum(d['peaks_equal'] for d in dev)} / {len(dev)}"],
        ["linie GT równe liniom z <code>gt_components</code>", f"największa różnica {fmt(max(d['lines_vs_gt_components_max_relative'] for d in dev))} wysokości"],
        ["Voigt generatora = <code>voigt_unit</code>", f"różnica do {fmt(max(d['generator_voigt_vs_voigt_unit_max'] for d in dev))}"],
        ["szum: std(dane − water − GT) / skonfigurowany, cała oś",
         f"{fmt(min(d['noise_ratio_full'] for d in dev))}–{fmt(max(d['noise_ratio_full'] for d in dev))}"],
        ["idealny picker (grupy GT jako piki)", "; ".join(f"czułość {pct(r['perfect']['recall'])}, precyzja {pct(r['perfect']['precision'])}, "
                                                          f"absurdy {r['perfect']['absurd']}" for r in sc["records"])],
        ["usunięte piki → „bez przyczyny”", "; ".join(f"{r['injected']['removed_found_missing_no_cause']}/{r['injected']['removed']}" for r in sc["records"])],
        ["rozbite piki → jedna para + jedno rozbicie", "; ".join(f"{r['injected']['split_peaks_one_paired_one_split']}/{r['injected']['split']}" for r in sc["records"])],
        ["piki zawyżone 3× → para i absurd", "; ".join(f"{r['injected']['raised_paired_and_absurd']}/{r['injected']['raised']}" for r in sc["records"])],
        ["piki tam, gdzie nic nie ma → bez wsparcia i absurd", "; ".join(f"{r['injected']['spurious_unsupported_and_absurd']}/{r['injected']['spurious']}" for r in sc["records"])],
        ["nietknięte piki oznaczone jako absurd", "; ".join(str(r["injected"]["untouched_absurd"]) for r in sc["records"])],
        ["wchłonięcie: pik-sąsiad z polem obu grup", "; ".join(", ".join(a["status"] for a in r["absorbed"]) for r in sc["records"])],
    ]))
    parts.append(table_html(["Monte Carlo: dopasowania LS w prawdziwym szumie", "dopasowań", "odchylenie pola: empiryczne / granica",
                             "odchylenie położenia: empiryczne / granica", "odchylenie pola: ścisłe CRB", "przy białym szumie", "granica LS"],
                            [[r["setup"], fmt(r["fits"]), " / ".join(fmt(v) for v in r["ratio_amplitude"]), " / ".join(fmt(v) for v in r["ratio_shift"]),
                              " / ".join(fmt(v) for v in r["sd_amplitude_strict_crb"]), " / ".join(fmt(v) for v in r["white_noise_sd_amplitude"]),
                              " / ".join(fmt(v) for v in r["sd_amplitude_bound"])] for r in mc]))
    nz = s["noise"]
    parts.append(f"<p class='small'>Szum (reszta GT 20 rekordów rozwojowych): autokorelacja {fmt(nz['acf'][1])} przy przesunięciu 1, "
                 f"{fmt(nz['acf'][15])} przy 15, {fmt(nz['acf'][16])} przy 16 i ~0 od 31; widmo mocy w paśmie 0,04–0,06 cyklu/punkt średnio "
                 f"{fmt(nz['psd_band_0.04_0.06_mean'])} poziomu białego, minimum {fmt(nz['psd_min'])} przy {fmt(nz['psd_min_frequency'])}, poniżej "
                 f"0,005 cyklu/punkt {fmt(nz['psd_below_0.005_mean'])} × poziom biały.</p>")
    parts.append("<h2>10. Odtworzenie</h2>" + table_html(["co", "jak"], [
        ["komendy", "<code>python scripts/csf_gt_vs_deeppicker.py --select | --noise | --check | --self-check | --measure | --screen | --sensitivity | --report</code>"],
        ["wyniki", f"<code>{html.escape(str(out))}</code>"], ["plik DP", f"<code>{html.escape(str(DEEPPICKER_H5))}</code> (sha256 {run['deeppicker_sha256'][:16]}…)"],
        ["ustawienia", f"<code>{html.escape(json.dumps(SETTINGS))}</code>"]]))
    # The trial's drawing script, without zoom on the mouse wheel: here the wheel has to scroll the page.
    parts.append(DRAW_SCRIPT.replace("scrollZoom: true", "scrollZoom: false") + "</body></html>")
    (out / "report.html").write_text("".join(parts), encoding="utf-8")
    print(f"report: {out / 'report.html'} ({(out / 'report.html').stat().st_size / 1e6:.1f} MB)")
    return 0


# ---- main ---------------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_c3_gt_vs_deeppicker")
    parser.add_argument("--workers", type=int, default=18)
    stages = parser.add_mutually_exclusive_group(required=True)
    for name in ("select", "noise", "check", "self-check", "measure", "screen", "sensitivity", "report"):
        stages.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.select:
        return stage_select(args.out)
    if args.noise:
        return stage_noise(args.out)
    if args.check:
        return stage_check(args.out)
    if args.self_check:
        return stage_self_check(args.out)
    if args.measure:
        return stage_measure(args.out, args.workers)
    if args.screen:
        return stage_screen(args.out, args.workers)
    if args.sensitivity:
        return stage_sensitivity(args.out, args.workers)
    return write_report(args.out)


if __name__ == "__main__":
    sys.exit(main())

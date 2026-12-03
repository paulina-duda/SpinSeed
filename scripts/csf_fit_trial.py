#!/usr/bin/env python3
"""Fit trial on six CSF spectra: DeepPicker baseline, picking and Voigt fit, with a report.

Three simulations of a CSF dataset (csf_c2 first), drawn with a fixed seed and
recorded before any fitting, and the three experimental pilot spectra go through
one procedure: reference to
the tallest TSP point, cut 0.5-4.2 ppm with a margin, baseline_1d, deep_picker_1d,
peak_fit_1d. A simulation enters as its record's `intensity`, water background
included, exactly as an experiment enters as its raw spectrum. For the simulations
the true components are rebuilt from metadata and moved, with the record's `water`,
onto the same axis and scale by the same transformation; they are never fitted to
anything. The result is one interactive HTML report for visual
assessment. The accepted idea is in docs/csf_fit_trial_plan.md.

A new dataset gets its own results folder: `--select DATASET.h5` draws its three
simulations by the rule of an earlier selection and writes selection.json there;
a second call without `--select` runs the trial.

Every tool setting is the tool's default, identical for the six spectra, except
-n_water 0 (the middle of the cut is not water) and -recon no (no extra files).
`--baseline arpls:L` replaces baseline_1d with arPLS from src/processing/baseline_fit.py
at a cutoff wavelength of L ppm, lam = (L / (2 pi step))^4 (accepted 2026-10-15);
deep_picker_1d and peak_fit_1d then get that corrected spectrum unchanged.
"""
import argparse
import hashlib
import html
import json
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy.special import wofz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from processing.baseline_fit import arpls_baseline  # noqa: E402
from run_deeppicker_on_h5 import read_peaklist_1d  # noqa: E402
from spinforge_paths import DATA_ROOT, TOOLS_ROOT  # noqa: E402

ROI = (0.5, 4.2)       # ppm, the range assessed and shown
MARGIN = 0.1           # ppm of context on each side, given to the tools but not shown
TSP_WINDOW = 0.05      # ppm around 0 in which the tallest point is the reference
TSP_SCALE = 1e6        # the reference height after scaling
PIVOT_KEYS = ("phase_pivot_ppm", "global_phase_pivot_ppm")

BASELINE_ARGS = ["-a", "1e14", "-b", "1.25", "-n_water", "0", "-method", "0"]
PICKER_ARGS = ["-scale", "5.5", "-scale2", "3.0", "-noise_level", "0", "-model", "2",
               "-auto_ppp", "yes", "-interp_step", "1.0", "-negative", "no"]
FITTER_ARGS = ["-method", "voigt", "-scale", "5.5", "-scale2", "3.0", "-noise_level", "0.0",
               "-maxround", "50", "-combine", "0.01", "-remove", "no", "-negative", "no",
               "-recon", "no", "-out_json", "yes", "-out_json_fname", "recon.json", "-individual", "yes"]

HEADER = re.compile(r"LEFT\s*=\s*(\S+)\s*ppm\.\s*RIGHT\s*=\s*(\S+)\s*ppm")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---- DeepPicker text format ---------------------------------------------------

def write_tool_txt(path: Path, ppm_descending: np.ndarray, values: np.ndarray) -> None:
    """Topspin ASCII as DeepPicker reads it.

    The tool takes the point spacing as (RIGHT - LEFT) / SIZE, so RIGHT has to be
    one step past the last point. Writing the last point there instead compresses
    its axis and moves reported positions by up to one grid step across the range.
    """
    step = (ppm_descending[-1] - ppm_descending[0]) / (len(ppm_descending) - 1)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"# LEFT = {float(ppm_descending[0])!r} ppm. RIGHT = {float(ppm_descending[-1] + step)!r} ppm.\n")
        handle.write(f"#\n# SIZE = {len(ppm_descending)} ( = number of points)\n#\n")
        handle.writelines(f"{float(v):.17g}\n" for v in values)


def read_tool_txt(path: Path) -> tuple[float, float, np.ndarray]:
    left = right = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            match = HEADER.search(line)
            if match:
                left, right = float(match.group(1)), float(match.group(2))
                break
    if left is None:
        raise ValueError(f"no LEFT/RIGHT header in {path}")
    return left, right, np.loadtxt(path, comments="#")


def run_tool(cmd: list[str], cwd: Path, log_name: str) -> dict:
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=False)
    seconds = time.perf_counter() - start
    (cwd / log_name).write_text(proc.stdout + ("\n--- stderr ---\n" + proc.stderr if proc.stderr else ""), encoding="utf-8")
    return {"cmd": cmd, "returncode": int(proc.returncode), "seconds": round(seconds, 2), "log": log_name}


# ---- loading and preparing ----------------------------------------------------

def load_spectrum(spec: dict, sources: dict) -> dict:
    path = sources[spec["kind"]]
    with h5py.File(path, "r") as handle:
        group = handle[spec["group"]]
        data = {"ppm": group["ppm"][:].astype(float), "intensity": group["intensity"][:].astype(float),
                "metadata": json.loads(group.attrs["metadata"])}
        if spec["kind"] == "simulation":
            data["water"] = group["water"][:].astype(float)
            data["manifest"] = json.loads(handle.attrs["dataset_metadata"])
    return data


def prepare(spec: dict, data: dict) -> dict:
    """Reference to the tallest TSP point on the whole spectrum, then cut with a margin."""
    ppm, signal = data["ppm"], data["intensity"]
    near = np.abs(ppm) <= TSP_WINDOW
    top = int(np.argmax(signal[near]))
    tsp_ppm, tsp_height = float(ppm[near][top]), float(signal[near][top])
    factor = TSP_SCALE / tsp_height
    x_full = ppm - tsp_ppm
    keep = (x_full >= ROI[0] - MARGIN) & (x_full <= ROI[1] + MARGIN)
    out = {"tsp_ppm": tsp_ppm, "tsp_height": tsp_height, "factor": factor, "keep": keep,
           "x": x_full[keep], "y": signal[keep] * factor,
           "original_ppm": ppm[keep], "original_intensity": signal[keep],
           "original_water": None, "water": None}
    if spec["kind"] == "simulation":
        # The record's own background, moved like the data. It is shown, never subtracted.
        water = data["water"]
        out.update(original_water=water[keep], water=water[keep] * factor,
                   water_at_tsp=float(water[near][top]),
                   tsp_height_without_water=float((signal - water)[near].max()))
    return out


def arpls_lambda(cutoff_ppm: float, step_ppm: float) -> float:
    """Stiffness at which the second-difference penalty passes a cutoff_ppm wave at half amplitude."""
    return (cutoff_ppm / (2 * np.pi * step_ppm)) ** 4


def run_arpls(folder: Path, prep: dict, cutoff_ppm: float) -> dict:
    """arPLS baseline of the prepared cut, written where baseline_1d would write its files."""
    start = time.perf_counter()
    x, y = prep["x"], prep["y"]
    step = float((x[-1] - x[0]) / (x.size - 1))
    lam = arpls_lambda(cutoff_ppm, step)
    baseline, _ = arpls_baseline(y, lam=lam)
    with open(folder / "baseline.txt", "w", encoding="utf-8") as handle:
        handle.writelines(f"{float(v):.17g}\n" for v in baseline[::-1])
    write_tool_txt(folder / "corrected.txt", x[::-1], (y - baseline)[::-1])
    cmd = ["arpls_baseline", f"cutoff_ppm={cutoff_ppm:g}", f"lam={lam:.6g}", "ratio=0.001", "max_iter=100"]
    (folder / "arpls.log").write_text(f"{' '.join(cmd)}\npoints {x.size}, step {step!r} ppm\n", encoding="utf-8")
    return {"cmd": cmd, "returncode": 0, "seconds": round(time.perf_counter() - start, 2), "log": "arpls.log"}


def run_tools(folder: Path, prep: dict, tools: Path, force: bool, baseline: dict) -> dict:
    """Baseline (baseline_1d or arPLS), deep_picker_1d and peak_fit_1d on the prepared cut, in the spectrum's folder."""
    record_path = folder / "commands.json"
    produced = ["input.txt", "baseline.txt", "corrected.txt", "peaks.tab", "fitted.tab", "recon.json"]
    if record_path.exists() and all((folder / name).exists() for name in produced) and not force:
        cached = json.loads(record_path.read_text())
        # Reused only when it was made with the same baseline correction.
        if baseline["method"] == "arpls":
            same = cached.get("arpls", {}).get("cmd", [])[:2] == ["arpls_baseline", f"cutoff_ppm={baseline['cutoff_ppm']:g}"]
        else:
            same = "baseline_1d" in cached
        if same:
            return cached
    folder.mkdir(parents=True, exist_ok=True)
    write_tool_txt(folder / "input.txt", prep["x"][::-1], prep["y"][::-1])
    record = {}
    steps = {}
    if baseline["method"] == "arpls":
        record["arpls"] = run_arpls(folder, prep, baseline["cutoff_ppm"])
    else:
        steps["baseline_1d"] = [str(tools / "baseline_1d"), "-in", "input.txt", "-out", "corrected.txt",
                                "-baseline_out", "baseline.txt", *BASELINE_ARGS]
    steps |= {
        "deep_picker_1d": [str(tools / "deep_picker_1d"), "-in", "corrected.txt", "-out", "peaks.tab", *PICKER_ARGS],
        "peak_fit_1d": [str(tools / "peak_fit_1d"), "-in", "corrected.txt", "-peak_in", "peaks.tab",
                        "-out", "fitted.tab", *FITTER_ARGS],
    }
    for name, cmd in steps.items():
        record[name] = run_tool(cmd, folder, f"{name}.log")
        if record[name]["returncode"] != 0:
            break
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def collect(folder: Path, prep: dict, record: dict) -> dict:
    """Read what the tools wrote and put it on the prepared axis."""
    x, y = prep["x"], prep["y"]
    n = x.size
    step = float((x[-1] - x[0]) / (n - 1))
    out = {"errors": [], "notes": []}
    for name, run in record.items():
        if run["returncode"] != 0:
            out["errors"].append(f"{name} zakończył się kodem {run['returncode']}")
    missing = [name for name in ("baseline.txt", "corrected.txt", "peaks.tab", "fitted.tab", "recon.json")
               if not (folder / name).exists()]
    if missing:
        out["errors"].append("brak plików: " + ", ".join(missing))
        return out

    baseline = np.loadtxt(folder / "baseline.txt")[::-1]
    left, right, corrected = read_tool_txt(folder / "corrected.txt")
    corrected = corrected[::-1]
    tool_step = (right - left) / n

    def to_ppm(tool_ppm):
        """A position on the tool's axis, as a position on the prepared axis via the point index."""
        return x[-1] - (np.asarray(tool_ppm, dtype=float) - left) / tool_step * step

    picked = read_peaklist_1d(folder / "peaks.tab")
    fitted = read_peaklist_1d(folder / "fitted.tab")
    try:
        recon = json.loads((folder / "recon.json").read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as error:
        out["errors"].append(f"recon.json nie daje się wczytać: {error}")
        recon = {}
    fit_sum = np.asarray([row[1] for row in recon.get("spectrum_recon") or []], dtype=float)[::-1]
    if fit_sum.size != n:
        out["errors"].append(f"suma dopasowania ma {fit_sum.size} punktów, widmo {n}")
        fit_sum = np.full(n, np.nan)

    def whole(value):
        return int(value) if np.isfinite(value) else -1

    peaks = []
    for row in fitted:
        # X_AXIS counts points from 1 along the descending axis the tool was given.
        position = float(x[-1] - (row["X_AXIS"] - 1.0) * step)
        peaks.append({"ppm": position, "height": row["HEIGHT"], "fwhm_points": row["XW"],
                      "fwhm_mppm": abs(row["XW"] * step) * 1e3, "sigma_points": row["SIMGAX"],
                      "gamma_points": row["GAMMAX"], "integral": row["INTEGRAL"], "confidence": row["CONFIDENCE"],
                      "rounds": whole(row["NROUND"]), "background": whole(row["BACKGROUND"]),
                      "tool_index": whole(row["INDEX"]), "tool_ppm": row["X_PPM"]})
    # The JSON lists the same peaks in the same order with full precision; the table rounds.
    params = recon.get("peak_params") or []
    if len(params) == len(peaks) and all(
            abs(float(to_ppm(q["position"])) - p["ppm"]) < 1e-3 * step for q, p in zip(params, peaks)):
        for q, p in zip(params, peaks):
            p.update(ppm=float(to_ppm(q["position"])), height=float(q["intensity"]),
                     sigma_points=abs(float(q["sigma"]) / tool_step), gamma_points=abs(float(q["gamma"]) / tool_step))
    else:
        out["notes"].append("parametry z recon.json nie odpowiadają tabeli fitted.tab jeden do jednego; użyto tabeli")
    finite = [all(np.isfinite(v) for v in peak.values()) for peak in peaks]
    if not all(finite):
        out["errors"].append(f"{len(finite) - sum(finite)} dopasowanych pików ma wartości nieskończone lub NaN")

    # Individual profiles are drawn from the fitted parameters. The tool's own
    # curves stop at about 1% of the height, which shows as steps when zoomed in;
    # where they exist the two must agree.
    curves, analytic_sum, worst_profile = [], np.zeros(n), 0.0
    tool_curves = recon.get("peaks_recon") or []
    for number, (peak, ok) in enumerate(zip(peaks, finite)):
        if not ok:
            curves.append((np.empty(0), np.empty(0)))
            continue
        sigma, gamma = peak["sigma_points"] * step, peak["gamma_points"] * step
        analytic_sum += peak["height"] * voigt_unit(x, peak["ppm"], sigma, gamma)
        reach = max(3.72 * sigma, 31.6 * gamma, 3 * step)          # down to 0.1% of the height
        near = np.flatnonzero(np.abs(x - peak["ppm"]) <= reach)
        curves.append((x[near], peak["height"] * voigt_unit(x[near], peak["ppm"], sigma, gamma)))
        if number < len(tool_curves) and peak["height"]:
            points = np.asarray(tool_curves[number], dtype=float)
            model = peak["height"] * voigt_unit(to_ppm(points[:, 0]), peak["ppm"], sigma, gamma)
            worst_profile = max(worst_profile, float(np.abs(model - points[:, 1]).max() / abs(peak["height"])))

    log = (folder / "deep_picker_1d.log").read_text(encoding="utf-8", errors="replace")
    noise = re.search(r"Noise level is estiamted to be ([-+0-9.eE]+)", log)
    version = re.search(r"DEEP Picker package Version (\S+)", log)
    out.update({
        "baseline": baseline, "corrected": corrected, "fit_sum": fit_sum, "residual": corrected - fit_sum,
        # peak_fit_1d also lists rows of height 0 and width 1 point; they add nothing to the fit.
        "curves": curves, "peaks": peaks, "peaks_finite": finite,
        "peaks_real": [ok and peak["height"] != 0 for peak, ok in zip(peaks, finite)],
        "picked": [{"ppm": float(x[-1] - (row["X_AXIS"] - 1.0) * step), "height": row["HEIGHT"]} for row in picked],
        "tool_noise": float(noise.group(1)) if noise else None,
        "tool_version": version.group(1) if version else None,
        "checks": {
            "points": int(n), "step_mppm": step * 1e3,
            "axis_uniform_max_dev_mppm": float(np.abs(np.diff(x) - step).max() * 1e3),
            "covers_roi_with_margin": bool(x[0] <= ROI[0] - MARGIN + abs(step) and x[-1] >= ROI[1] + MARGIN - abs(step)),
            "tool_header_left_right": [left, right],
            "corrected_minus_input_plus_baseline_max": float(np.abs(corrected - (y - baseline)).max()),
            "all_finite": bool(all(np.isfinite(a).all() for a in (y, baseline, corrected, fit_sum))),
            "profile_from_parameters_vs_tool_curve_max_relative": worst_profile,
            "sum_of_all_profiles_vs_tool_sum_max": float(np.nanmax(np.abs(analytic_sum - fit_sum))),
        },
    })
    return out


def voigt_unit(x, centre: float, sigma: float, gamma: float):
    """Voigt profile of unit height at its centre, as peak_fit_1d defines it.

    sigma is the Gaussian standard deviation and gamma the Lorentzian half-width
    at half maximum, both in the units of x.
    """
    if sigma <= 0:
        return gamma * gamma / ((x - centre) ** 2 + gamma * gamma) if gamma > 0 else np.zeros_like(x)
    scale = sigma * np.sqrt(2.0)
    return np.real(wofz(((x - centre) + 1j * gamma) / scale)) / np.real(wofz(1j * gamma / scale))


# ---- ground truth for the simulations -----------------------------------------

def gt_components(data: dict, prep: dict) -> dict:
    """Every signal of the record rebuilt from metadata, on the prepared axis and scale.

    The rebuild is the one the round-trip test uses. Phase pivots are saved on the
    axis as generated and positions after the reference shift, so the pivots move
    by that shift first. Nothing here looks at the fit.
    """
    from scipy.interpolate import CubicSpline
    from scipy.signal import find_peaks
    from spinforge_simulator import apply_phase_distortion
    from test_roundtrip import rebuild_signal

    metadata, ppm = data["metadata"], data["ppm"]
    shift, scale = float(metadata["reference_shift"]), float(metadata["reference_scale_factor"])
    entries = [(entry, float(entry["concentration"])) for entry in metadata["metabolites_used"]]
    standard = metadata.get("standard_used")
    if standard and standard.get("signals"):
        factor = float(standard["signals"][0].get("manual_standard_scale_factor", 1.0))
        entries.append((standard, float(standard["concentration"]) * factor))

    keep, x = prep["keep"], prep["x"]
    total_full = np.zeros_like(ppm)
    components, lines, zero, worst_split = [], [], 0, 0.0
    for entry, concentration in entries:
        for order, saved in enumerate(entry["signals"]):
            signal = dict(saved)
            for key in PIVOT_KEYS:
                if signal.get(key) is not None:
                    signal[key] = float(signal[key]) - shift
            profile = rebuild_signal(ppm, signal, concentration)
            profile = apply_phase_distortion(profile, ppm, signal["global_phase0_deg"], signal["global_phase1_deg"],
                                             signal["global_phase_pivot_ppm"]) * scale
            total_full += profile
            if not np.any(profile):
                zero += 1
                continue
            centres = np.asarray(signal["positions"], dtype=float) - prep["tsp_ppm"]
            if not np.any((centres >= ROI[0]) & (centres <= ROI[1])):
                continue
            # Each Voigt line of the multiplet on its own: the same rebuild with every
            # other line's height set to zero. Phases, flips and ripple act on the sum
            # linearly, so the lines must add back up to the multiplet; that is checked.
            parts = np.zeros_like(profile)
            for line_index in range(len(signal["heights"])):
                single = dict(signal, heights=[h if j == line_index else 0.0 for j, h in enumerate(signal["heights"])])
                part = rebuild_signal(ppm, single, concentration)
                part = apply_phase_distortion(part, ppm, signal["global_phase0_deg"], signal["global_phase1_deg"],
                                              signal["global_phase_pivot_ppm"]) * scale
                parts += part
                part = part[keep] * prep["factor"]
                if not np.any(part):
                    continue
                near = np.flatnonzero(np.abs(part) > 1e-4 * np.abs(part).max())
                a, b = max(near[0] - 5, 0), min(near[-1] + 6, part.size)
                lines.append((x[a:b], part[a:b]))
            worst_split = max(worst_split, float(np.abs(parts - profile).max() / np.abs(profile).max()))
            curve = profile[keep] * prep["factor"]
            # One stretch around the lines; the far tails add nothing to see.
            strong = np.flatnonzero(np.abs(curve) > 1e-4 * np.abs(curve).max())
            lo, hi = max(strong[0] - 5, 0), min(strong[-1] + 6, curve.size)
            spline = CubicSpline(x[lo:hi], curve[lo:hi])
            dense_x = np.linspace(x[lo], x[hi - 1], (hi - lo - 1) * 20 + 1)
            dense_y = spline(dense_x)
            tops, _ = find_peaks(dense_y, height=0.01 * dense_y.max())
            inside = (centres >= x[lo]) & (centres <= x[hi - 1])
            index = int(signal.get("signal_index", order))
            hmdb_id = str(entry["hmdb_id"])
            components.append({
                "hmdb_id": hmdb_id, "name": entry.get("name") or hmdb_id, "signal_index": index,
                "standard": bool(entry.get("standard")),
                "concentration": concentration, "x": x[lo:hi], "y": curve[lo:hi],
                "centres": centres, "centre_heights": np.where(inside, spline(np.clip(centres, x[lo], x[hi - 1])), np.nan),
                "maxima": dense_x[tops], "maxima_heights": dense_y[tops],
                "phased": bool(signal.get("phase_applied") or any(signal.get("subpeak_phase0_deg") or [])
                               or signal["global_phase0_deg"] or signal["global_phase1_deg"]),
            })
    components.sort(key=lambda c: -float(np.mean(c["centres"])))

    total = total_full[keep] * prep["factor"]
    shown = np.zeros_like(total)
    for component in components:
        lo = int(np.searchsorted(x, component["x"][0]))
        shown[lo:lo + component["y"].size] += component["y"]
    manifest = data["manifest"]
    c, window = float(manifest.get("noise_colored_strength", 0.0)), int(manifest.get("noise_colored_window", 31))
    mix = np.sqrt((1 - c) ** 2 + c ** 2 + 2 * c * (1 - c) / np.sqrt(window)) if c > 0 else 1.0
    residual = (data["intensity"] - data["water"]) - total_full
    expected = float(manifest["noise_level"]) * mix * float(np.abs(total_full).max())
    return {"total": total, "rest": total - shown, "components": components, "lines": lines,
            "lines_vs_multiplet_max_relative": worst_split, "zero_amplitude_signals": zero,
            "signals_rebuilt": sum(len(entry["signals"]) for entry, _ in entries),
            "input_minus_gt_std": float(residual.std()), "configured_noise": expected,
            "input_minus_gt_max_sigma": float(np.abs(residual).max() / residual.std())}


# ---- report ---------------------------------------------------------------------

def clip(x, *arrays):
    inside = (x >= ROI[0]) & (x <= ROI[1])
    return (x[inside], *[a[inside] for a in arrays])


def figure(spec: dict, prep: dict, fit: dict, truth: dict | None, baseline_label: str):
    """The spectrum's plot. Every curve lies on the prepared grid, which is uniform, so the
    report stores no x values: full-length curves carry their first point and step, and
    the single-peak curves the grid index where each stretch starts (expanded in the page)."""
    import plotly.graph_objects as go

    grid = prep["x"]
    step = float((grid[-1] - grid[0]) / (grid.size - 1))
    inside = (grid >= ROI[0]) & (grid <= ROI[1])
    first = int(np.flatnonzero(inside)[0])
    fig = go.Figure()

    def small(values):
        """Single precision is plenty for drawing; exact numbers are in the files."""
        return np.asarray(values, dtype=np.float32)

    def line(name, y, color, **extra):
        fig.add_trace(go.Scattergl(x0=float(grid[first]), dx=step, y=small(y[inside]), mode="lines", name=name,
                                   line={"color": color, "width": 1.3, **extra.pop("line", {})},
                                   hovertemplate="%{x:.5f} ppm<br>%{y:.5g}<extra>" + name + "</extra>", **extra))

    def stretches(name, pieces, color, count=None, **extra):
        """Many short curves as one trace, a gap between them so that one does not run into the next.

        Drawn as SVG, not WebGL: with WebGL, plotly needs about 5 s per mouse move to find
        the hovered point among a few hundred thousand gapped points, and the page freezes.
        """
        segments, ys = [], [np.empty(0)]
        for px, py in pieces:
            keep = (px >= ROI[0]) & (px <= ROI[1])
            if keep.any():
                segments.append([int(np.searchsorted(grid, px[keep][0])), int(keep.sum())])
                ys += [py[keep], [np.nan]]
        fig.add_trace(go.Scatter(y=small(np.concatenate(ys)), mode="lines", name=f"{name} ({len(segments) if count is None else count})",
                                   meta={"segments": segments, "x0": float(grid[0]), "dx": step},
                                   line={"color": color, "width": 1.0},
                                   hovertemplate="%{x:.5f} ppm<br>%{y:.5g}<extra>" + name + "</extra>", **extra))

    line("wejście (przed korektą bazową)", prep["y"], "#8c8c8c")
    line(f"{baseline_label} (odejmowana)", fit["baseline"], "#ff7f0e", line={"dash": "dash"})
    line("suma dopasowanych profili", fit["fit_sum"], "#d62728")
    line("reszta: po korekcie − suma dopasowania", fit["residual"], "#2ca02c", visible="legendonly")
    real = [(peak, curve) for peak, curve, ok in zip(fit["peaks"], fit["curves"], fit["peaks_real"]) if ok]
    stretches("pojedyncze dopasowane piki", [curve for _, curve in real], "#e377c2", visible="legendonly",
              count=sum(1 for peak, _ in real if ROI[0] <= peak["ppm"] <= ROI[1]))
    if truth is not None:
        line("GT: suma komponentów, bez szumu i bez tła", truth["total"], "#000000")
        stretches("GT: pojedyncze linie Voigta", truth["lines"], "#9467bd")

    fig.update_layout(
        template="plotly_white", height=800, margin={"l": 70, "r": 20, "t": 40, "b": 50},
        xaxis={"title": "ppm względem TSP", "range": [ROI[1], ROI[0]]},
        yaxis={"title": "wysokość (TSP = 1 000 000)"},
        # The legend sits under the plot so that the spectrum takes the full width.
        legend={"font": {"size": 11}, "orientation": "h", "x": 0.0, "xanchor": "left", "y": -0.09, "yanchor": "top",
                "entrywidth": 0.25, "entrywidthmode": "fraction"}, hovermode="closest", uirevision=spec["key"])
    return fig


def fact_rows(spec, prep, fit, record, truth, rop) -> list[tuple[str, str]]:
    checks = fit["checks"]
    finite_peaks = sum(fit["peaks_finite"])
    real = [p for p, ok in zip(fit["peaks"], fit["peaks_real"]) if ok]
    in_roi = sum(1 for p in real if ROI[0] <= p["ppm"] <= ROI[1])
    rows = [
        ("identyfikator", f"{spec['dataset']} / {spec['group']}"),
        ("źródło", spec["source_label"]),
        ("TSP", f"najwyższy punkt w {prep['tsp_ppm'] * 1e3:+.3f} mppm na osi źródłowej, wysokość {prep['tsp_height']:.6g}; "
                f"mnożnik skali {prep['factor']:.6g}"
                + (f"; względem Rop z anotacji {100 * (prep['tsp_height'] / rop - 1):+.2f}%" if rop else "")
                + (f"; w tym punkcie water = {prep['water_at_tsp']:.5g}, więc wysokość jest o "
                   f"{100 * (prep['tsp_height'] / prep['tsp_height_without_water'] - 1):+.3f}% inna niż liczona na "
                   f"intensity − water ({prep['tsp_height_without_water']:.6g})" if truth is not None else "")),
        ("wycinek", f"{checks['points']} punktów, krok {checks['step_mppm']:.4f} mppm; narzędzia dostały "
                    f"{ROI[0] - MARGIN:g}–{ROI[1] + MARGIN:g} ppm, raport pokazuje {ROI[0]:g}–{ROI[1]:g} ppm"),
        ("czas obliczeń", ", ".join(f"{name} {run['seconds']:.1f} s" for name, run in record.items())
         + f"; razem {sum(run['seconds'] for run in record.values()):.1f} s"),
        ("piki", f"wykryte {len(fit['picked'])}, dopasowane {len(real)} (w pokazanym zakresie {in_roi}); "
                 f"z flagą BACKGROUND narzędzia: {sum(p['background'] == 1 for p in real)}; "
                 f"z liczbą rund równą limitowi 50: {sum(p['rounds'] >= 50 for p in real)}. Narzędzie zwróciło też "
                 f"{len(fit['peaks']) - len(real)} wierszy o wysokości 0 i szerokości 1 punktu; nie są ani liczone, "
                 "ani rysowane, zostają w fitted_peaks.tsv"),
        ("szum wg narzędzia", f"{fit['tool_noise']:.4g}" if fit["tool_noise"] is not None else "nie odczytano"),
        ("baza", f"od {fit['baseline'].min():.5g} do {fit['baseline'].max():.5g}, średnio {fit['baseline'].mean():.5g}"
                 + (f" — prawdziwe tło (water) od {prep['water'].min():.5g} do {prep['water'].max():.5g}, średnio "
                    f"{prep['water'].mean():.5g}; baza − water od {truth['baseline_minus_water'][0]:.5g} do "
                    f"{truth['baseline_minus_water'][1]:.5g}, średnio {truth['baseline_minus_water'][2]:.5g} "
                    "(wszystko na całym wycinku podanym narzędziu)" if truth is not None else
                    " — wejście to surowe 1r, baza zawiera rzeczywiste tło widma")),
        ("kontrola techniczna",
         f"wartości skończone: {'tak' if checks['all_finite'] and finite_peaks == len(fit['peaks']) else 'NIE'}; "
         f"oś równomierna (odchyłka {checks['axis_uniform_max_dev_mppm']:.1e} mppm); "
         f"po korekcie = wejście − baza z dokładnością {checks['corrected_minus_input_plus_baseline_max']:.3g}; "
         f"pojedyncze piki są narysowane z dopasowanych parametrów do 0,1% wysokości i zgadzają się z profilami zapisanymi "
         f"przez narzędzie co do {checks['profile_from_parameters_vs_tool_curve_max_relative']:.1e} wysokości; suma wszystkich "
         f"profili odbiega od sumy podanej przez narzędzie najwyżej o {checks['sum_of_all_profiles_vs_tool_sum_max']:.3g}"),
    ]
    if truth is not None:
        rows.append(("GT", f"{len(truth['components'])} sygnałów ze środkiem linii w pokazanym zakresie, rozbitych na "
                           f"{len(truth['lines'])} pojedynczych linii Voigta (z {truth['signals_rebuilt']} odtworzonych sygnałów; "
                           f"{truth['zero_amplitude_signals']} o zerowej amplitudzie pominięto); suma linii odtwarza multiplet "
                           f"z dokładnością {truth['lines_vs_multiplet_max_relative']:.1e} jego wysokości. intensity − water − suma GT: odchylenie {truth['input_minus_gt_std']:.2f} przy "
                           f"skonfigurowanym szumie {truth['configured_noise']:.2f}, największa reszta "
                           f"{truth['input_minus_gt_max_sigma']:.1f} σ — czyli sam szum"))
    else:
        rows.append(("GT", "brak — widmo eksperymentalne; krzywe dopasowania nie są prawdą odniesienia"))
    rows.append(("błędy", "; ".join(fit["errors"]) or "brak"))
    if fit["notes"]:
        rows.append(("uwagi", "; ".join(fit["notes"])))
    return rows


def write_report(path: Path, items: list, run_info: dict) -> None:
    from plotly.offline import get_plotlyjs

    dataset = run_info["selection"]["simulations"][0]["dataset"]

    # Colours are fixed: left to a dark browser theme the tables turn dark under dark text.
    style = ("html{color-scheme:light;background:#fff}"
             "body{font-family:system-ui,sans-serif;margin:24px;color:#222;background:#fff}"
             "table{border-collapse:collapse;margin:8px 0 14px}td,th{border:1px solid #ccc;padding:4px 8px;"
             "font-size:13px;vertical-align:top;text-align:left;color:#222;background:#fff}th{background:#f3f3f3}"
             "h2{margin-top:36px}a{color:#0b57d0}code{background:#f3f3f3;color:#222;padding:1px 4px}"
             ".small{font-size:13px;color:#444}")
    parts = [f"<!doctype html><html lang='pl'><head><meta charset='utf-8'><meta name='color-scheme' content='light'>"
             f"<title>Próba dopasowania 6 widm CSF — {html.escape(dataset)}, {html.escape(run_info['baseline']['label'])}</title>"
             f"<style>{style}</style><script>{get_plotlyjs()}</script></head><body>",
             f"<h1>Próba dopasowania sześciu widm CSF, symulacje {html.escape(dataset)}: {html.escape(run_info['baseline']['label'])} "
             "→ wykrycie pików → profile Voigta</h1>",
             f"<p class='small'>Wygenerowano {run_info['created_at']}. Narzędzia: DeepPicker {run_info['tool_version']} "
             f"(commit {run_info['tool_commit'][:7]}). {run_info['baseline']['description']} Ustawienia wykrywania "
             "i dopasowania domyślne, jednakowe dla sześciu widm; zmienione tylko "
             "<code>-recon no</code> (bez dodatkowych plików). "
             "Czasy mierzono przy sześciu widmach liczonych równolegle. Wszystkie krzywe mają wspólną oś (ppm względem "
             "najwyższego punktu TSP) i wspólną skalę (TSP = 1 000 000); żadna nie jest normalizowana osobno.</p>",
             "<h3>Jak czytać</h3><ul class='small'>"
             "<li>Kliknięcie pozycji w legendzie włącza lub wyłącza krzywą; dwuklik zostawia tylko ją. Powiększanie: "
             "przeciągnięcie myszą, powrót: dwuklik na wykresie.</li>"
             "<li><b>Wejście</b> to widmo przed korektą: w symulacji <code>intensity</code> z rekordu (sygnały, szum "
             "i tło <code>water</code>), w eksperymencie surowe 1r. Niczego się od niego wcześniej nie odejmuje.</li>"
             "<li>Narzędzia dopasowują widmo po korekcie, czyli wejście − oszacowana linia bazowa (ta krzywa nie jest "
             "rysowana). Wejście i baza są więc w skali z tłem, a suma dopasowania, reszta, piki i GT bez tła.</li>"
             "<li><b>GT</b> (tylko symulacje) to sygnały odtworzone z metadanych generatora, bez szumu i bez tła, "
             "przeniesione tą samą transformacją osi i skali co dane. „Pojedyncze linie Voigta” to każda linia każdego "
             "multipletu osobno, jedną krzywą, tak jak pojedyncze dopasowane piki. GT nie było "
             "do niczego dopasowywane ani nie ustalało liczby, pozycji czy startu pików.</li>"
             "<li>W widmach eksperymentalnych nie ma GT; dopasowane piki są wynikiem narzędzia, nie prawdą.</li>"
             "<li>Wykres rysuje się dopiero, gdy się do niego przewinie.</li></ul>",
             "<h3>Sześć widm</h3><table><tr><th>#</th><th>widmo</th><th>źródło</th><th>punkty / krok</th>"
             "<th>piki wykryte / dopasowane</th><th>czas</th><th>błędy</th></tr>"]
    for number, item in enumerate(items, start=1):
        spec, fit, record = item["spec"], item["fit"], item["record"]
        parts.append(
            f"<tr><td>{number}</td><td><a href='#{spec['key']}'>{html.escape(spec['dataset'] + ' / ' + spec['group'])}</a></td>"
            f"<td>{html.escape(spec['source_label'])}</td><td>{fit['checks']['points']} / {fit['checks']['step_mppm']:.3f} mppm</td>"
            f"<td>{len(fit['picked'])} / {sum(fit['peaks_real'])}</td><td>{sum(r['seconds'] for r in record.values()):.0f} s</td>"
            f"<td>{html.escape('; '.join(fit['errors']) or 'brak')}</td></tr>")
    parts.append("</table>")
    for number, item in enumerate(items, start=1):
        spec = item["spec"]
        kind = "symulacja" if spec["kind"] == "simulation" else "eksperyment"
        parts.append(f"<h2 id='{spec['key']}'>{number}. {html.escape(spec['group'])} — {kind}</h2><table>")
        parts.extend(f"<tr><th>{html.escape(k)}</th><td>{html.escape(v)}</td></tr>" for k, v in item["facts"])
        parts.append("</table>")
        # "</" inside the JSON would end the script element; "<\\/" is the same JSON string.
        parts.append(f"<div id='fig-{spec['key']}' class='lazy-fig' data-key='{spec['key']}' "
                     f"style='width:100%;height:{item['figure'].layout.height}px'></div>"
                     f"<script type='application/json' id='json-{spec['key']}'>"
                     + item["figure"].to_json().replace("</", "<\\/") + "</script>")
    parts.append("<h2>Odtworzenie</h2><table>")
    parts.extend(f"<tr><th>{html.escape(k)}</th><td><code>{html.escape(str(v))}</code></td></tr>"
                 for k, v in run_info["reproduction"].items())
    parts.append("</table>" + DRAW_SCRIPT + "</body></html>")
    path.write_text("".join(parts), encoding="utf-8")


# Draws each plot when it comes within 600 px of the screen, so that the six do not all start at once,
# and rebuilds the x values of the many-curve traces from their grid segments.
DRAW_SCRIPT = """<script>
(function () {
  const config = {responsive: true, scrollZoom: true, displaylogo: false};
  function expand(trace) {
    const m = trace.meta;
    if (!m || !m.segments) return;
    let n = 0;
    for (const s of m.segments) n += s[1] + 1;
    const x = new Float64Array(n);
    let k = 0;
    for (const [start, count] of m.segments) {
      for (let i = 0; i < count; i++) x[k++] = m.x0 + (start + i) * m.dx;
      x[k++] = NaN;
    }
    trace.x = x;
  }
  function draw(div) {
    const fig = JSON.parse(document.getElementById('json-' + div.dataset.key).textContent);
    fig.data.forEach(expand);
    Plotly.newPlot(div, fig.data, fig.layout, config);
  }
  function check() {
    document.querySelectorAll('.lazy-fig:not([data-drawn])').forEach(function (d) {
      const r = d.getBoundingClientRect();
      if (r.bottom > -600 && r.top < window.innerHeight + 600) { d.dataset.drawn = '1'; draw(d); }
    });
  }
  window.addEventListener('scroll', check, {passive: true});
  window.addEventListener('resize', check);
  check();
})();
</script>"""


# ---- selection ------------------------------------------------------------------

def write_selection(out: Path, simulations: Path, like: Path) -> int:
    """Draw the three simulations of a dataset by an earlier selection's rule and record them.

    The rule, the seed and the three experiments come from that earlier selection, so a
    new dataset is drawn exactly as the first one was. It is written before anything is
    fitted, and an existing selection is never replaced.
    """
    target = out / "selection.json"
    if target.exists():
        print(f"FAIL: {target} exists; a selection is never redrawn")
        return 1
    earlier = json.loads(like.read_text())
    provenance = {}
    with open(simulations.with_suffix(".provenance.tsv"), encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        for line in handle:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            provenance[int(row["spectrum_id"])] = row
    rows = []
    with h5py.File(simulations, "r") as handle:
        count = json.loads(handle.attrs["dataset_metadata"])["actual_count"]
        for index in (int(i) for i in np.random.default_rng(earlier["seed"]).choice(count, size=3, replace=False)):
            row = provenance[index]
            metadata = json.loads(handle[row["group"]].attrs["metadata"])
            if metadata.get("spectrum_id") != index:
                print(f"FAIL: {row['group']} holds spectrum_id {metadata.get('spectrum_id')}, provenance says {index}")
                return 1
            rows.append({"dataset": simulations.stem, "group": row["group"], "spectrum_id": index,
                         "water_id": row["water_id"], "water_source": row["water_source"],
                         "water_augmented": row["water_augmented"], "profile_id": row["profile_id"],
                         **({"line_shape_source": row["line_shape_source"]} if row.get("line_shape_source") else {}),
                         "phase_tier": metadata.get("phase", {}).get("profile_tier"),
                         "metabolites": len(metadata["metabolites_used"]),
                         "signals": sum(len(entry["signals"]) for entry in metadata["metabolites_used"])})
    selection = {"recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                 "rule": earlier["rule"], "seed": earlier["seed"], "rule_and_experiments_from": str(like.resolve()),
                 "simulations_source": str(simulations.resolve()), "experiments_source": earlier["experiments_source"],
                 "simulations": rows, "experiments": earlier["experiments"]}
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"selection: {target}: " + ", ".join(r["group"] for r in rows))
    return 0


# ---- main -----------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_c2_fit_trial",
                        help="results folder; it must already hold selection.json unless --select writes it")
    parser.add_argument("--select", type=Path, default=None, metavar="DATASET_H5",
                        help="draw this dataset's three simulations, write selection.json into --out and stop")
    parser.add_argument("--select-like", type=Path, default=DATA_ROOT / "derived/csf_c2_fit_trial/selection.json",
                        help="earlier selection whose rule, seed and experiments --select reuses")
    parser.add_argument("--selection", type=Path, default=None,
                        help="selection.json to use instead of the one in --out (a variant of an earlier trial)")
    parser.add_argument("--baseline", default="baseline_1d", metavar="baseline_1d|arpls:L",
                        help="baseline correction before picking: DeepPicker's baseline_1d, or arPLS at a cutoff of L ppm")
    parser.add_argument("--tools", type=Path, default=TOOLS_ROOT / "DeepPicker/build")
    parser.add_argument("--jobs", type=int, default=6, help="spectra processed at once")
    parser.add_argument("--force", action="store_true", help="run the tools again even when their output exists")
    args = parser.parse_args()
    if args.select:
        return write_selection(args.out, args.select, args.select_like)

    if args.baseline == "baseline_1d":
        baseline = {"method": "baseline_1d", "args": BASELINE_ARGS, "label": "baza baseline_1d",
                    "description": "Korekta bazowa: <code>baseline_1d</code> z ustawieniami domyślnymi i "
                                   "<code>-n_water 0</code> (środek wycinka nie jest wodą)."}
    elif args.baseline.startswith("arpls:"):
        cutoff = float(args.baseline.split(":", 1)[1])
        baseline = {"method": "arpls", "cutoff_ppm": cutoff, "label": f"baza arPLS, L = {cutoff:g} ppm",
                    "description": f"Korekta bazowa: arPLS z <code>src/processing/baseline_fit.py</code> zamiast "
                                   f"<code>baseline_1d</code>, sztywność L = {cutoff:g} ppm, czyli λ = (L / (2π · krok "
                                   "siatki))⁴, inne ustawienia domyślne; wybór Pauliny z 2026-10-15."}
    else:
        parser.error("--baseline is baseline_1d or arpls:L")
    selection_path = args.selection or args.out / "selection.json"
    selection = json.loads(selection_path.read_text())
    sources = {"simulation": Path(selection["simulations_source"]), "experiment": Path(selection["experiments_source"])}
    with h5py.File(sources["simulation"], "r") as handle:
        count = json.loads(handle.attrs["dataset_metadata"])["actual_count"]
    drawn = [int(i) for i in np.random.default_rng(selection["seed"]).choice(count, size=3, replace=False)]
    if drawn != [s["spectrum_id"] for s in selection["simulations"]]:
        print("FAIL: selection.json does not hold the spectra its own rule draws")
        return 1

    specs = [{"kind": "simulation", "key": f"sim_{s['group']}", "group": s["group"], "dataset": s["dataset"],
              "source_label": f"water {s['water_id']} ({s['water_source']}), profil {s['profile_id']}, faza: {s['phase_tier']}"
                              + (f", kształt linii: TSP z {s['line_shape_source']}" if s.get("line_shape_source") else "")}
             for s in selection["simulations"]]
    specs += [{"kind": "experiment", "key": f"exp_{e['group']}", "group": e["group"], "dataset": e["dataset"],
               "source_label": e["source"]} for e in selection["experiments"]]
    loaded = {spec["key"]: load_spectrum(spec, sources) for spec in specs}
    prepared = {spec["key"]: prepare(spec, loaded[spec["key"]]) for spec in specs}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        records = dict(zip([s["key"] for s in specs], pool.map(
            lambda spec: run_tools(args.out / spec["key"], prepared[spec["key"]], args.tools, args.force, baseline),
            specs)))

    items, summary = [], []
    for spec in specs:
        key, folder = spec["key"], args.out / spec["key"]
        data, prep, record = loaded[key], prepared[key], records[key]
        fit = collect(folder, prep, record)
        if "corrected" not in fit:
            print(f"FAIL: {key}: {'; '.join(fit['errors'])}")
            return 1
        truth = gt_components(data, prep) if spec["kind"] == "simulation" else None
        if truth is not None:
            error = fit["baseline"] - prep["water"]
            truth["baseline_minus_water"] = [float(error.min()), float(error.max()), float(error.mean())]
        rop = (data["metadata"].get("rop") or {}).get("height") if spec["kind"] == "experiment" else None

        arrays = {"ppm": prep["x"], "input": prep["y"], "baseline": fit["baseline"], "corrected": fit["corrected"],
                  "fit_sum": fit["fit_sum"], "residual": fit["residual"], "original_ppm": prep["original_ppm"],
                  "original_intensity": prep["original_intensity"]}
        if truth is not None:
            arrays.update(original_water=prep["original_water"], water=prep["water"], gt_sum=truth["total"])
        np.savez_compressed(folder / "arrays.npz", **arrays)
        with open(folder / "fitted_peaks.tsv", "w", encoding="utf-8") as handle:
            columns = ["ppm", "height", "fwhm_mppm", "fwhm_points", "sigma_points", "gamma_points", "integral",
                       "confidence", "rounds", "background", "tool_index", "tool_ppm"]
            handle.write("\t".join(["row", *columns, "in_shown_range"]) + "\n")
            for row, peak in enumerate(fit["peaks"]):
                handle.write("\t".join([str(row), *[repr(peak[c]) for c in columns],
                                        str(ROI[0] <= peak["ppm"] <= ROI[1])]) + "\n")
        if truth is not None:
            with open(folder / "gt_components.tsv", "w", encoding="utf-8") as handle:
                handle.write("hmdb_id\tname\tsignal_index\tphased\tcentres_ppm\tmaxima_ppm\tmaxima_height\n")
                for comp in truth["components"]:
                    handle.write("\t".join([
                        comp["hmdb_id"], comp["name"], str(comp["signal_index"]), str(comp["phased"]),
                        ";".join(f"{v:.6f}" for v in comp["centres"]), ";".join(f"{v:.6f}" for v in comp["maxima"]),
                        ";".join(f"{v:.6g}" for v in comp["maxima_heights"])]) + "\n")

        facts = fact_rows(spec, prep, fit, record, truth, rop)
        items.append({"spec": spec, "fit": fit, "record": record, "facts": facts,
                      "figure": figure(spec, prep, fit, truth, baseline["label"])})
        summary.append({
            "key": key, "dataset": spec["dataset"], "group": spec["group"], "kind": spec["kind"],
            "tsp_ppm_on_source_axis": prep["tsp_ppm"], "tsp_height_source_units": prep["tsp_height"], "scale_factor": prep["factor"],
            "rop_from_annotation": rop, "seconds": {name: run["seconds"] for name, run in record.items()},
            "picked_peaks": len(fit["picked"]), "fitted_peaks": len(fit["peaks"]),
            "fitted_peaks_nonzero": int(sum(fit["peaks_real"])), "zero_height_rows": len(fit["peaks"]) - int(sum(fit["peaks_real"])),
            "tool_noise": fit["tool_noise"],
            "baseline_min_max_mean": [float(fit["baseline"].min()), float(fit["baseline"].max()), float(fit["baseline"].mean())],
            "checks": fit["checks"], "errors": fit["errors"], "notes": fit["notes"],
            "gt": None if truth is None else {k: truth[k] for k in (
                "signals_rebuilt", "zero_amplitude_signals", "input_minus_gt_std", "configured_noise", "input_minus_gt_max_sigma",
                "baseline_minus_water", "lines_vs_multiplet_max_relative")}
            | {"components_shown": len(truth["components"]), "lines_shown": len(truth["lines"]), "water_at_tsp_source_units": prep["water_at_tsp"],
               "tsp_height_without_water_source_units": prep["tsp_height_without_water"],
               "water_min_max_mean": [float(prep["water"].min()), float(prep["water"].max()), float(prep["water"].mean())]},
            "commands": {name: " ".join(run["cmd"]) for name, run in record.items()},
        })

    def git(folder, *command):
        return subprocess.run(["git", "-C", str(folder), *command], text=True, capture_output=True).stdout.strip()

    run_info = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "tool_version": items[0]["fit"]["tool_version"], "tool_commit": git(args.tools.parent, "rev-parse", "HEAD"),
        "tool_binaries_sha256": {n: sha256(args.tools / n) for n in ("baseline_1d", "deep_picker_1d", "peak_fit_1d")},
        "script_commit": git(ROOT, "rev-parse", "HEAD"), "script_dirty": bool(git(ROOT, "status", "--porcelain")),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__},
        "settings": {"roi_ppm": ROI, "margin_ppm": MARGIN, "tsp_window_ppm": TSP_WINDOW, "tsp_scale": TSP_SCALE,
                     "baseline": {k: v for k, v in baseline.items() if k != "description"},
                     "deep_picker_1d": PICKER_ARGS, "peak_fit_1d": FITTER_ARGS},
        "baseline": baseline, "selection_file": str(selection_path.resolve()), "selection": selection, "spectra": summary,
        "reproduction": {
            "komenda": f"python scripts/csf_fit_trial.py --out {args.out}"
                       + (f" --selection {args.selection}" if args.selection else "")
                       + (f" --baseline {args.baseline}" if args.baseline != "baseline_1d" else ""),
            "skrypt": f"{ROOT / 'scripts/csf_fit_trial.py'} (commit {git(ROOT, 'rev-parse', '--short', 'HEAD')})",
            "narzędzia": str(args.tools),
            "korekta bazowa": (" ".join(BASELINE_ARGS) if baseline["method"] == "baseline_1d"
                               else f"arPLS, L = {baseline['cutoff_ppm']:g} ppm (λ w arpls.log każdego widma)"),
            "deep_picker_1d": " ".join(PICKER_ARGS), "peak_fit_1d": " ".join(FITTER_ARGS),
            "wybór widm": f"selection.json z {selection['recorded_at']}: {selection['rule']}",
            "wyniki": str(args.out),
            "w katalogu każdego widma": "input.txt, baseline.txt, corrected.txt, peaks.tab, fitted.tab, recon.json, "
                                        "fitted_peaks.tsv, arrays.npz, commands.json, logi narzędzi; w symulacjach gt_components.tsv",
        },
    }
    (args.out / "run.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_report(args.out / "report.html", items, run_info)
    print(f"report: {args.out / 'report.html'}")
    for entry in summary:
        print(f"{entry['key']}: picked {entry['picked_peaks']}, fitted {entry['fitted_peaks']}, "
              f"seconds {sum(entry['seconds'].values()):.0f}, errors {entry['errors'] or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

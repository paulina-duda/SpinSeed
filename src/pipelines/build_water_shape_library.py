#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the water shape library: background shapes from a few CSF presat experiments.

Two steps, with the owner's choice between them:
  candidates  extract the curve from every allowed experiment and report how well
              it hugs each spectrum, so that three can be chosen;
  build       write the chosen ones, with what the generator needs to set their
              amplitude from the simulated signal (`water_amplitude_mode: signal_level`).

The curve is extracted as the first water library's was (NMR-CSF
src/pipelines/water_modeling.py, extract_water_curve and remove_local_peak, ported
below): ASLS with p 0.005 and 10 iterations, lam 1e5 in the water region 4.2-5.5 ppm
and 1e8 outside it, blended over 0.02 ppm, on the experiment's own grid; then moved
onto the library axis, its edges flattened and the anomeric glucose at 5.23 ppm
bridged. Unlike the first library no synthetic water line is added. On a 0.00017
ppm grid this curve follows the lower envelope of the spectrum, including the
carpet of overlapping line tails in crowded regions, which the simulated lines lack.

Which experiments may be used is the owner's decision of 2026-10-14
(docs/csf_water_background.md); it is written out below rather than inferred.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spinforge_paths import DATA_ROOT  # noqa: E402
from spinforge_provenance import file_digest  # noqa: E402
from processing.baseline_fit import baseline_asls  # noqa: E402
from processing.experimental_spectra import (find_experiments, read_experiment,  # noqa: E402
                                             source_files, tsp_aligned)
from processing.signal_level import LEVEL_MARGIN, LEVEL_SIGNALS, signal_heights, signal_level  # noqa: E402

SERIES = ("CSF_2xx control", "CSF_B 100 ul D2O", "CSF_B text export")
ALLOWED = {
    "CSF_284_4_control_D2O_TSP_256_presat": SERIES[0],
    "CSF_285_7_control_D2O_TSP_256_presat": SERIES[0],
    "CSF_286_8_control_D2O_TSP_256_presat": SERIES[0],
    "CSF_288_10_control_D2O_TSP_256_presat": SERIES[0],
    "CSF_289_11_control_D2O_TSP_256_presat": SERIES[0],
    "CSF_290_12_control_D2O_TSP_256_presat": SERIES[0],
    "CSF_291_13_control_D2O_TSP_256_presat": SERIES[0],
    "CSF_B_12_norma_100ulD2O_TSP_256_presat": SERIES[1],
    "CSF_B_13_norma_100ulD2O_TSP_256_presat": SERIES[1],
    "CSF_B_10_norma_presat": SERIES[2],
    "CSF_B_11_norma_presat": SERIES[2],
    "CSF_B_23_control_presat": SERIES[2],
    "CSF_B_24_control_presat": SERIES[2],
    "CSF_B_5_norma_presat": SERIES[2],
    "CSF_B_6_norma_presat": SERIES[2],
}
EXCLUDED = {
    "CSF_279_1_control_D2O_TSP_256_presat": "pilot experiment, may be tested in spinsense-ml",
    "CSF_281_3_control_D2O_TSP_256_presat": "pilot experiment, may be tested in spinsense-ml",
    "CSF_283_5_5A_control_D2O_TSP_256_presat": "pilot experiment, may be tested in spinsense-ml",
    "CSF_B_14_norma_100ulD2O_TSP_256_presat": "water source in the fit trial, development data",
    "CSF_284_6_5B_control_D2O_TSP_256_presat": "water source in the fit trial, development data",
    "CSF_287_9_control_D2O_TSP_256_presat": "dispersive water residue; background 42% of the tallest peak",
    "CSF_280_2_control_D2O_TSP_256_presat": "negative baseline",
    "CSF_B_15_norma_100ulD2O_TSP_256_presat": "background 14% of the tallest peak, high water foot",
}
METHOD = {
    "name": "asls", "p": 0.005, "niter": 10, "lam_water": 1e5, "lam_outside": 1e8,
    "water_region_ppm": [4.2, 5.5], "blend_width_ppm": 0.02, "edge_blend_width_ppm": 0.2,
    "glucose_center_ppm": 5.23, "glucose_half_width_ppm": 0.06, "glucose_blend_width_ppm": 0.02,
    "synthetic_water_line": False,
    "ported_from": "NMR-CSF src/pipelines/water_modeling.py (extract_water_curve, remove_local_peak)",
}
AXIS = (-0.6, 10.2, 30000)
ANCHOR_WINDOW = (3.70, 3.80)
LOW_WINDOW = (3.70, 3.80)
PEAK_WINDOW = (0.5, 4.2)
CLEAN_WINDOWS = ((0.3, 0.6), (9.2, 10.0))
CUT_WINDOW = (0.5, 4.2)
CUT_SIGMAS = 3.0
GAIN_TRANSITIONS = ((4.2, 4.5), (5.2, 5.5))
# The first library adds a synthetic water line at 4.79 ppm; its curves are compared away from it.
OLD_LIBRARY_COMPARE = ((0.5, 4.2), (5.5, 10.0))
SHORT_TAILS = ("_control_D2O_TSP_256_presat", "_norma_100ulD2O_TSP_256_presat", "_norma_presat",
               "_control_presat")


def short(source: str) -> str:
    for tail in SHORT_TAILS:
        source = source.replace(tail, "")
    return source


def window(ppm, low, high):
    return (ppm >= low) & (ppm <= high)


def measure(ppm, y) -> float:
    """The owner's illustration: lowest point in 3.70-3.80 ppm, % of the tallest in 0.5-4.2 ppm."""
    return float(100.0 * y[window(ppm, *LOW_WINDOW)].min() / y[window(ppm, *PEAK_WINDOW)].max())


# ---- extraction, ported from NMR-CSF src/pipelines/water_modeling.py -------------

def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def remove_local_peak(ppm, base, center, half_width, blend_width):
    """Bridge `center ± half_width` with a straight line, blended back over `blend_width`."""
    ppm = np.asarray(ppm, dtype=float)
    original = np.asarray(base, dtype=float)
    left_idx = int(np.argmin(np.abs(ppm - (center - half_width))))
    right_idx = int(np.argmin(np.abs(ppm - (center + half_width))))
    if left_idx == right_idx:
        return original
    left_idx, right_idx = min(left_idx, right_idx), max(left_idx, right_idx)
    replaced = original.copy()
    t = (np.arange(left_idx, right_idx + 1) - left_idx) / max(right_idx - left_idx, 1)
    replaced[left_idx:right_idx + 1] = original[left_idx] * (1.0 - t) + original[right_idx] * t
    w = np.clip(_smoothstep((half_width + blend_width - np.abs(ppm - center)) / blend_width), 0.0, 1.0)
    return w * replaced + (1.0 - w) * original


def extract_curve(ppm, y, target):
    """Two ASLS baselines blended across the water region, on the experiment's grid.

    Returns the curve on the experiment's grid and on `target`.
    """
    m = METHOD
    inside = baseline_asls(y, lam=m["lam_water"], p=m["p"], niter=m["niter"])
    outside = baseline_asls(y, lam=m["lam_outside"], p=m["p"], niter=m["niter"])
    low, high = m["water_region_ppm"]
    w = max(float(m["blend_width_ppm"]), 1e-6)
    weight = _smoothstep((ppm - (low - w)) / (2.0 * w)) * (1.0 - _smoothstep((ppm - (high - w)) / (2.0 * w)))
    native = weight * inside + (1.0 - weight) * outside

    left_slope = (native[1] - native[0]) / (ppm[1] - ppm[0])
    right_slope = (native[-1] - native[-2]) / (ppm[-1] - ppm[-2])
    curve = np.interp(target, ppm, native)
    curve = np.where(target < ppm[0], native[0] + left_slope * (target - ppm[0]), curve)
    curve = np.where(target > ppm[-1], native[-1] + right_slope * (target - ppm[-1]), curve)

    edge = float(m["edge_blend_width_ppm"])
    left_edge, right_edge = float(target.min()), float(target.max())
    left_val = float(np.median(curve[target <= left_edge + edge]))
    right_val = float(np.median(curve[target >= right_edge - edge]))
    left_weight = _smoothstep((target - left_edge) / edge)
    right_weight = _smoothstep((right_edge - target) / edge)
    curve = left_weight * curve + (1.0 - left_weight) * left_val
    curve = right_weight * curve + (1.0 - right_weight) * right_val

    curve = remove_local_peak(target, curve, m["glucose_center_ppm"], m["glucose_half_width_ppm"],
                              m["glucose_blend_width_ppm"])
    return native, curve


# ---- candidates ---------------------------------------------------------------------

def old_library_curves(path: Path) -> dict:
    curves = {}
    if path.is_file():
        with h5py.File(path, "r") as h5:
            for key in h5:
                if key.startswith("water_0") and isinstance(h5[key], h5py.Group):
                    meta = json.loads(h5[key].attrs["metadata"])
                    if not meta.get("augmented"):
                        curves[meta["source"]] = (h5[key]["ppm"][:], h5[key]["water"][:])
    return curves


def extract_all(root: Path, old_library: Path) -> tuple[list, dict]:
    found = find_experiments(root)
    missing = [name for name in ALLOWED if name not in found]
    if missing:
        raise FileNotFoundError(f"allowed experiments not found under {root}: {missing}")
    target = np.linspace(*AXIS)
    old = old_library_curves(old_library)
    rows = []
    for source, series in ALLOWED.items():
        mode, path = found[source]
        raw_ppm, raw = read_experiment(mode, path)
        ppm, y, scale = tsp_aligned(raw_ppm, raw)
        native, curve = extract_curve(ppm, y, target)
        residual_windows = [y[window(ppm, *w)] - native[window(ppm, *w)] for w in CLEAN_WINDOWS]
        residual = np.concatenate(residual_windows)
        sigma = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
        bias = [float(np.median(r) / sigma) for r in residual_windows]
        cut = window(ppm, *CUT_WINDOW)
        anchor = float(np.median(curve[window(target, *ANCHOR_WINDOW)]))
        row = {
            "source": source, "short": short(source), "series": series, "mode": mode, "path": str(path),
            "files": {p.name: file_digest(p) for p in source_files(mode, path)},
            "scale_factor": float(scale), "shift_delta_ppm": float(raw_ppm[np.argmax(np.where(
                np.abs(raw_ppm) <= 0.2, raw, -np.inf))]),
            "noise_sigma": sigma, "bias_low_window": bias[0], "bias_high_window": bias[1],
            "cut_share": float(np.mean(native[cut] > y[cut] + CUT_SIGMAS * sigma)),
            "heights": signal_heights(ppm, y), "anchor": anchor,
            "valley": float(y[window(ppm, *LOW_WINDOW)].min()), "measure": measure(ppm, y),
            "ppm_native": ppm, "y_native": y, "native": native, "curve": curve,
        }
        if source in old:
            old_ppm, old_curve = old[source]
            compare = np.logical_or.reduce([window(target, *w) for w in OLD_LIBRARY_COMPARE])
            row["old_library_max_abs_diff"] = float(
                np.abs(curve[compare] - np.interp(target[compare], old_ppm, old_curve)).max())
        rows.append(row)
    reference = {name: float(np.median([r["heights"][name] for r in rows])) for name in LEVEL_SIGNALS}
    for row in rows:
        row["level"] = signal_level(row["heights"], reference)
        row["ratio"] = row["anchor"] / row["level"]
    return rows, reference


def propose(rows: list) -> list:
    """Per series, the curve that cuts into the spectrum least, then sits closest in clean windows."""
    chosen = []
    for series in SERIES:
        members = [r for r in rows if r["series"] == series]
        members.sort(key=lambda r: (round(r["cut_share"], 4), max(abs(r["bias_low_window"]),
                                                                   abs(r["bias_high_window"]))))
        chosen.append(members[0]["source"])
    return chosen


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", "-C", str(ROOT.parent), *args], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def table_row(row: dict, proposal: list) -> dict:
    out = {k: row[k] for k in ("short", "series", "mode", "scale_factor", "noise_sigma", "bias_low_window",
                               "bias_high_window", "cut_share", "level", "anchor", "ratio", "valley", "measure")}
    out["old_library_max_abs_diff"] = row.get("old_library_max_abs_diff", float("nan"))
    out["proposed"] = row["source"] in proposal
    out["source"] = row["source"]
    return out


def write_candidates(out_dir: Path, rows: list, reference: dict, proposal: list) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    out_dir.mkdir(parents=True, exist_ok=True)
    columns = list(table_row(rows[0], proposal))
    with (out_dir / "candidates.tsv").open("w") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            values = table_row(row, proposal)
            handle.write("\t".join(f"{values[c]:.6g}" if isinstance(values[c], float) else str(values[c])
                                   for c in columns) + "\n")
    with h5py.File(out_dir / "candidates.h5", "w") as h5:
        h5.create_dataset("ppm", data=np.linspace(*AXIS), compression="gzip")
        for i, row in enumerate(rows):
            group = h5.create_group(f"candidate_{i:02d}")
            group.create_dataset("water", data=row["curve"], compression="gzip")
            group.attrs["metadata"] = json.dumps({k: v for k, v in table_row(row, proposal).items()})

    titles = []
    for row in rows:
        mark = " — PROPOZYCJA" if row["source"] in proposal else ""
        titles.append(f"{row['short']} ({row['series']}){mark}: wchodzi w widmo {100 * row['cut_share']:.2f}% "
                      f"punktów, przesunięcie w czystych oknach {row['bias_low_window']:+.1f}σ / "
                      f"{row['bias_high_window']:+.1f}σ")
        titles.append(f"{row['short']}: obszar wody")
    fig = make_subplots(rows=len(rows), cols=2, column_widths=[0.72, 0.28], subplot_titles=titles,
                        vertical_spacing=0.25 / len(rows), horizontal_spacing=0.05)
    target = np.linspace(*AXIS)
    for i, row in enumerate(rows, start=1):
        for col, (low, high) in ((1, (0.5, 4.25)), (2, (4.2, 5.6))):
            keep = window(row["ppm_native"], low, high)
            ckeep = window(target, low, high)
            fig.add_trace(go.Scattergl(x=row["ppm_native"][keep][::3], y=row["y_native"][keep][::3],
                                       line=dict(color="#4a6fa5", width=1), name="widmo",
                                       legendgroup="widmo", showlegend=i == 1 and col == 1), row=i, col=col)
            fig.add_trace(go.Scattergl(x=target[ckeep][::2], y=row["curve"][ckeep][::2],
                                       line=dict(color="#c0392b", width=2), name="krzywa ASLS",
                                       legendgroup="krzywa", showlegend=i == 1 and col == 1), row=i, col=col)
            top = float(row["curve"][ckeep].max())
            bottom = float(min(row["curve"][ckeep].min(), 0.0))
            span = top - bottom
            fig.update_yaxes(range=[bottom - 0.15 * span, top + (2.0 if col == 1 else 0.3) * span], row=i, col=col)
            fig.update_xaxes(autorange="reversed", row=i, col=col)
    fig.update_layout(height=330 * len(rows), template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                      title="Kandydaci na kształty tła: widmo (TSP = 10⁶) i krzywa ASLS",
                      legend=dict(orientation="h", y=1.0 + 30 / (330 * len(rows)), x=0))
    fig.write_html(out_dir / "candidates.html", include_plotlyjs=True, full_html=True)
    run = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "script": str(Path(__file__).relative_to(ROOT.parent)), "git": git_state(),
           "method": METHOD, "axis": AXIS, "reference_heights": reference, "proposal": proposal,
           "allowed": ALLOWED, "excluded": EXCLUDED}
    (out_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")


# ---- build --------------------------------------------------------------------------

def resolve(selection: list, rows: list) -> list:
    chosen = []
    for item in selection:
        matches = [r for r in rows if r["source"] == item or r["short"] == item]
        if len(matches) != 1:
            raise ValueError(f"{item!r} names {len(matches)} allowed experiments; use a short name such as "
                             f"{rows[0]['short']}")
        chosen.append(matches[0])
    return chosen


def write_library(path: Path, chosen: list, rows: list, reference: dict, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; use --overwrite deliberately")
    ratios = {r["source"]: r["ratio"] for r in rows}
    measures = {r["source"]: r["measure"] for r in rows}
    library = {
        "kind": "water_shapes", "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": {"script": str(Path(__file__).relative_to(ROOT.parent)), "git": git_state()},
        "method": METHOD, "axis_ppm": [AXIS[0], AXIS[1], AXIS[2]],
        "amplitude": {
            "mode": "signal_level",
            "anchor_window_ppm": list(ANCHOR_WINDOW),
            "level_signals_ppm": {k: list(v) for k, v in LEVEL_SIGNALS.items()},
            "level_margin_ppm": LEVEL_MARGIN,
            "reference_heights": reference,
            "ratio_range": [float(min(ratios.values())), float(max(ratios.values()))],
            "ratios": ratios,
            "gain_transitions_ppm": [list(t) for t in GAIN_TRANSITIONS],
        },
        "measure_reference": {"low_window_ppm": list(LOW_WINDOW), "peak_window_ppm": list(PEAK_WINDOW),
                              "min": float(min(measures.values())), "median": float(np.median(list(measures.values()))),
                              "max": float(max(measures.values())), "values": measures},
        "allowed": ALLOWED, "excluded": EXCLUDED, "selected": [r["source"] for r in chosen],
    }
    target = np.linspace(*AXIS)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with h5py.File(partial, "w") as h5:
        h5.attrs["library_metadata"] = json.dumps(library)
        for i, row in enumerate(chosen):
            group = h5.create_group(f"water_{i:04d}")
            group.create_dataset("ppm", data=target, compression="gzip")
            group.create_dataset("water", data=row["curve"], compression="gzip")
            group.attrs["metadata"] = json.dumps({
                "source": row["source"], "series": row["series"], "mode": row["mode"], "path": row["path"],
                "source_files": row["files"], "scale_factor": row["scale_factor"],
                "shift_delta_ppm": row["shift_delta_ppm"], "anchor": row["anchor"], "level": row["level"],
                "ratio": row["ratio"], "augmented": False, "method": METHOD["name"],
            })
    partial.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["candidates", "build"])
    parser.add_argument("--root", type=Path, default=DATA_ROOT / "experimental/Grouped/1H_D2O_presat")
    parser.add_argument("--old-library", type=Path, default=DATA_ROOT / "derived/presat/water_library.h5",
                        help="first library, used only to check that the extraction is unchanged")
    parser.add_argument("--out-dir", type=Path, default=DATA_ROOT / "derived/presat/water_shapes_asls_v1_candidates")
    parser.add_argument("--select", nargs="+", default=None, help="build: experiments to keep, short names")
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "derived/presat/water_shapes_asls_v1.h5")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows, reference = extract_all(args.root, args.old_library)
    proposal = propose(rows)
    print(f"{'short':12s} {'series':18s} {'cut %':>6s} {'bias lo':>8s} {'bias hi':>8s} {'level':>6s} "
          f"{'anchor':>8s} {'ratio':>8s} {'measure':>7s} {'vs old':>8s}")
    for r in rows:
        print(f"{r['short']:12s} {r['series']:18s} {100 * r['cut_share']:6.2f} {r['bias_low_window']:+8.2f} "
              f"{r['bias_high_window']:+8.2f} {r['level']:6.2f} {r['anchor']:8.0f} {r['ratio']:8.0f} "
              f"{r['measure']:7.2f} {r.get('old_library_max_abs_diff', float('nan')):8.2f}"
              + ("  <- proposed" if r["source"] in proposal else ""))
    if args.step == "candidates":
        write_candidates(args.out_dir, rows, reference, proposal)
        print(f"proposal: {[short(s) for s in proposal]}; written to {args.out_dir}")
        return
    if not args.select:
        raise SystemExit("build needs --select with the chosen experiments")
    chosen = resolve(args.select, rows)
    write_library(args.output, chosen, rows, reference, args.overwrite)
    print(f"library with {[r['short'] for r in chosen]} written to {args.output}")


if __name__ == "__main__":
    main()

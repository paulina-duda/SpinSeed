#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure the TSP line shape of the allowed CSF experiments for the generator.

Each allowed experiment (the pool of src/pipelines/build_water_shape_library.py)
gives one pair: the Lorentzian half width and the Gaussian standard deviation of a
Voigt fitted to its TSP line, with phase, a straight background and the two 29Si
satellites in the model (processing/line_shape.py). With
`line_shape_mode: tsp_pairs` the generator gives every line of a simulated
spectrum the pair of one experiment, so a simulated spectrum looks shimmed and
processed like a real one. The acetate singlet at 1.92 ppm is fitted as well, only
to show how far TSP stands from a metabolite: TSP binds to proteins and its
Lorentzian part comes out broader.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spinforge_paths import DATA_ROOT  # noqa: E402
from processing.experimental_spectra import find_experiments, read_experiment, tsp_aligned  # noqa: E402
from processing.line_shape import SIGMA_FLOOR_PPM, fit_voigt  # noqa: E402
from pipelines.build_water_shape_library import ALLOWED, EXCLUDED, short  # noqa: E402

FREQ_MHZ = 500.2423461256   # freq_mhz of the CSF configs; widths are kept in ppm, Hz only for reading
TSP_WINDOW = (0.0, 0.04)
ACETATE_WINDOW = (1.92, 0.012)


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", "-C", str(ROOT.parent), *args], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def spread(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"min": float(values.min()), "median": float(np.median(values)), "max": float(values.max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DATA_ROOT / "experimental/Grouped/1H_D2O_presat")
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "derived/line_shape/tsp_voigt_pairs_v1.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output} exists; use --overwrite deliberately")

    found = find_experiments(args.root)
    pairs, acetate = [], []
    print(f"{'spectrum':12s} | TSP: {'L Hz':>5s} {'G Hz':>5s} {'Voigt':>5s} {'phase':>6s} {'sat %':>5s} {'J Hz':>5s} {'rms %':>5s}"
          f" | acetate: {'L Hz':>5s} {'G Hz':>5s} {'Voigt':>5s} {'rms %':>5s}")
    for source, series in ALLOWED.items():
        ppm, y, _ = tsp_aligned(*read_experiment(*found[source]))
        tsp = fit_voigt(ppm, y, TSP_WINDOW[0], TSP_WINDOW[1], FREQ_MHZ, satellites=True)
        ace = fit_voigt(ppm, y, ACETATE_WINDOW[0], ACETATE_WINDOW[1], FREQ_MHZ)
        pairs.append({"source": source, "series": series, **tsp})
        acetate.append({"source": source, **ace})
        print(f"{short(source):12s} | {tsp['lorentz_fwhm_hz']:5.2f} {tsp['gauss_fwhm_hz']:5.2f} {tsp['voigt_fwhm_hz']:5.2f} "
              f"{tsp['phase_deg']:6.2f} {100 * tsp['satellite_fraction']:5.2f} {tsp['satellite_j_hz']:5.2f} "
              f"{100 * tsp['relative_rms']:5.2f} | {ace['lorentz_fwhm_hz']:5.2f} {ace['gauss_fwhm_hz']:5.2f} "
              f"{ace['voigt_fwhm_hz']:5.2f} {100 * ace['relative_rms']:5.2f}")
    content = {
        "kind": "line_shape_pairs", "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": {"script": str(Path(__file__).relative_to(ROOT.parent)), "git": git_state()},
        "line": "TSP", "freq_mhz": FREQ_MHZ, "sigma_floor_ppm": SIGMA_FLOOR_PPM,
        "model": {"profile": "Voigt (Lorentzian half width gamma, Gaussian standard deviation sigma, ppm)",
                  "phase": "zero order, fitted", "background": "straight line, fitted",
                  "satellites": "29Si at +-J/2, shared fractional height, both fitted",
                  "window_ppm": [TSP_WINDOW[0] - TSP_WINDOW[1], TSP_WINDOW[0] + TSP_WINDOW[1]],
                  "spectra": "TSP-aligned and scaled as processing/experimental_spectra.tsp_aligned"},
        "summary": {"tsp_lorentz_fwhm_hz": spread([p["lorentz_fwhm_hz"] for p in pairs]),
                    "tsp_gauss_fwhm_hz": spread([p["gauss_fwhm_hz"] for p in pairs]),
                    "acetate_lorentz_fwhm_hz": spread([a["lorentz_fwhm_hz"] for a in acetate]),
                    "acetate_gauss_fwhm_hz": spread([a["gauss_fwhm_hz"] for a in acetate]),
                    "tsp_minus_acetate_lorentz_hz": spread(
                        [t["lorentz_fwhm_hz"] - a["lorentz_fwhm_hz"] for t, a in zip(pairs, acetate)])},
        "allowed": ALLOWED, "excluded": EXCLUDED,
        "pairs": pairs, "acetate_for_comparison": acetate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(content, indent=2) + "\n")
    s = content["summary"]
    print(f"TSP Lorentz FWHM {s['tsp_lorentz_fwhm_hz']['min']:.2f}-{s['tsp_lorentz_fwhm_hz']['max']:.2f} Hz, Gauss "
          f"{s['tsp_gauss_fwhm_hz']['min']:.2f}-{s['tsp_gauss_fwhm_hz']['max']:.2f} Hz; TSP minus acetate Lorentz "
          f"median {s['tsp_minus_acetate_lorentz_hz']['median']:+.2f} Hz; written to {args.output}")


if __name__ == "__main__":
    main()

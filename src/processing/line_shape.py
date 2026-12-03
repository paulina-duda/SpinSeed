#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Line shape measured on an experimental line and handed to the simulation.

`fit_voigt` fits one Voigt line, as the generator draws it (Lorentzian half width
gamma, Gaussian standard deviation sigma, both in ppm), together with a zero-order
phase and a straight background; with `satellites` it adds the two 29Si satellites
of TSP at +-J/2 with a shared fractional height. In a spectrum the Gaussian part
comes from the field inhomogeneity across the sample and is common to every line,
while the Lorentzian part is relaxation plus the exponential window of processing.

A line shape pair is one (gamma, sigma) from the TSP of an allowed experiment
(src/pipelines/build_line_shape_pairs.py). With `line_shape_mode: tsp_pairs` the
generator gives every line of a simulated spectrum the same pair, drawn from a
stream of its own so that no other draw of the generator moves.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import wofz

LINE_SHAPE_STREAM = 0x4C494E45   # keeps the line shape draws apart from every other stream
SIGMA_FLOOR_PPM = 1e-5           # a Voigt needs sigma > 0; 1e-5 ppm is 0.01 Hz at 500 MHz
GAUSS_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


def voigt_complex(x, centre, area, gamma, sigma):
    """Area-normalized Voigt times `area`: real part absorption, imaginary part dispersion."""
    return area * wofz(((x - centre) + 1j * gamma) / (sigma * np.sqrt(2.0))) / (sigma * np.sqrt(2.0 * np.pi))


def voigt_fwhm(lorentz_fwhm, gauss_fwhm):
    """Olivero and Longbothum's approximation, within 0.02%."""
    return 0.5346 * lorentz_fwhm + np.sqrt(0.2166 * lorentz_fwhm ** 2 + gauss_fwhm ** 2)


def fit_voigt(ppm, y, centre: float, half_width: float, freq_mhz: float, satellites: bool = False,
              search: float = 0.002) -> dict:
    """One Voigt line near `centre`, its phase and a straight background, fitted in `centre ± half_width`.

    Two starting shapes, mostly Lorentzian and mostly Gaussian, are tried and the better fit kept.
    """
    ppm = np.asarray(ppm, dtype=float)
    y = np.asarray(y, dtype=float)
    inside = (ppm >= centre - half_width) & (ppm <= centre + half_width)
    x, d = ppm[inside], y[inside]
    near = np.abs(x - centre) <= search
    c0 = float(x[near][np.argmax(d[near])])
    height = float(d[near].max() - np.median(d))
    j0 = 6.6 / freq_mhz

    def model(p):
        c, area, gamma, sigma, phase, b0, b1 = p[:7]
        line = voigt_complex(x, c, area, gamma, sigma)
        if satellites:
            fraction, coupling = p[7], p[8]
            line = line + fraction * (voigt_complex(x, c - coupling / 2, area, gamma, sigma)
                                      + voigt_complex(x, c + coupling / 2, area, gamma, sigma))
        return (line * np.exp(1j * phase)).real + b0 + b1 * (x - c)

    best = None
    for g0, s0 in ((0.0012, 0.0004), (0.0003, 0.0014)):
        peak_density = float(voigt_complex(np.array([0.0]), 0.0, 1.0, g0, s0).real[0])
        p0 = [c0, height / peak_density, g0, s0, 0.0, float(np.median(d)), 0.0]
        lower = [c0 - search, 0.0, 1e-6, 1e-6, -0.5, -np.inf, -np.inf]
        upper = [c0 + search, np.inf, 0.01, 0.01, 0.5, np.inf, np.inf]
        if satellites:
            p0 += [0.025, j0]
            lower += [0.0, 5.0 / freq_mhz]
            upper += [0.06, 8.0 / freq_mhz]
        result = least_squares(lambda p: model(p) - d, p0, bounds=(lower, upper), x_scale="jac", max_nfev=20000)
        if best is None or result.cost < best.cost:
            best = result
    p = best.x
    residual = model(p) - d
    lorentz = 2.0 * p[2] * freq_mhz
    gauss = GAUSS_FWHM * p[3] * freq_mhz
    out = {
        "centre_ppm": float(p[0]), "gamma_ppm": float(p[2]), "sigma_ppm": float(p[3]),
        "lorentz_fwhm_hz": float(lorentz), "gauss_fwhm_hz": float(gauss),
        "voigt_fwhm_hz": float(voigt_fwhm(lorentz, gauss)), "phase_deg": float(np.degrees(p[4])),
        "height": height, "relative_rms": float(np.sqrt(np.mean(residual ** 2)) / height),
    }
    if satellites:
        out.update({"satellite_fraction": float(p[7]), "satellite_j_hz": float(p[8] * freq_mhz)})
    return out


def line_shape_stream(seed: int, index: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(index), LINE_SHAPE_STREAM])


def load_line_shape_pairs(path) -> tuple[list, dict]:
    """The pairs of a pairs file, sigma floored, and the file's other fields."""
    content = json.loads(Path(path).read_text())
    pairs = [{**pair, "sigma_ppm": max(float(pair["sigma_ppm"]), SIGMA_FLOOR_PPM)} for pair in content["pairs"]]
    if not pairs:
        raise ValueError(f"{path} lists no line shape pairs")
    return pairs, {k: v for k, v in content.items() if k != "pairs"}

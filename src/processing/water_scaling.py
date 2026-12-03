#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Water background whose amplitude follows the simulated signal.

A shape library entry (src/pipelines/build_water_shape_library.py) is a background
curve in its source experiment's TSP scale. Outside the water region it is
rescaled so that its anchor, the median over 3.70-3.80 ppm, equals the simulated
signal level times a ratio drawn log-uniformly from the range the allowed
experiments span. Inside the water region it keeps its TSP scale, because there the
residue of the water line does not grow with the signal; the two meet over smooth
transitions. A small multiplicative warp and tilt make each record's shape its own.

The draws come from a stream of their own, so switching this mode on leaves every
other draw of the generator, and therefore the simulated signal, unchanged. The
returned metadata rebuilds the curve without the stream (`rebuild_water`).
"""

from __future__ import annotations

import numpy as np

from processing.baseline_augment import resample_baseline
from processing.signal_level import signal_heights, signal_level

WATER_STREAM = 0x57415445   # keeps the water draws apart from every other stream


def water_stream(seed: int, index: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(index), WATER_STREAM])


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def gain_profile(ppm, gain_outside: float, transitions) -> np.ndarray:
    """`gain_outside` away from the water region, 1 inside it, smooth in between."""
    (a0, a1), (b0, b1) = transitions
    inside = _smoothstep((ppm - a0) / (a1 - a0)) * (1.0 - _smoothstep((ppm - b0) / (b1 - b0)))
    return inside + (1.0 - inside) * gain_outside


def _shape(ppm, entry, gain_outside, transitions, knots_ppm, offsets, tilt, centre, span):
    curve = resample_baseline(entry["ppm"], entry["water"], ppm) * gain_profile(ppm, gain_outside, transitions)
    if len(knots_ppm):
        curve = curve * (1.0 + np.interp(ppm, knots_ppm, offsets))
    return curve * (1.0 + tilt * (ppm - centre) / span)


def signal_scaled_water(ppm, entry: dict, amplitude: dict, signal, rng: np.random.Generator,
                        warp_strength: float = 0.0, warp_knots: int = 8, tilt_range: float = 0.0,
                        ratio_range=None) -> tuple[np.ndarray, dict]:
    """The background for one record and what rebuilds it.

    `signal` is the simulated spectrum before the background is added, on `ppm`;
    `amplitude` is the `amplitude` block of the library's `library_metadata`.
    """
    ppm = np.asarray(ppm, dtype=float)
    heights = signal_heights(ppm, signal)
    level = signal_level(heights, amplitude["reference_heights"])
    low, high = [float(v) for v in (ratio_range or amplitude["ratio_range"])]
    ratio = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    gain_outside = level * ratio / float(entry["metadata"]["anchor"])
    if warp_strength > 0 and warp_knots >= 2:
        knots_ppm = np.linspace(float(ppm.min()), float(ppm.max()), int(warp_knots))
        offsets = rng.normal(0.0, warp_strength, size=int(warp_knots))
    else:
        knots_ppm, offsets = np.empty(0), np.empty(0)
    tilt = float(rng.uniform(-tilt_range, tilt_range)) if tilt_range > 0 else 0.0
    centre, span = float(np.mean(ppm)), float(ppm.max() - ppm.min())
    transitions = amplitude["gain_transitions_ppm"]
    curve = _shape(ppm, entry, gain_outside, transitions, knots_ppm, offsets, tilt, centre, span)
    meta = {
        "signal_level": level, "signal_heights": heights, "ratio_drawn": ratio, "ratio_range": [low, high],
        "gain_outside": gain_outside, "gain_transitions_ppm": [list(t) for t in transitions],
        "warp_strength": float(warp_strength), "warp_knots_ppm": knots_ppm.tolist(),
        "warp_offsets": offsets.tolist(), "tilt": tilt, "tilt_centre_ppm": centre, "tilt_span_ppm": span,
    }
    return curve, meta


def rebuild_water(ppm, entry: dict, meta: dict) -> np.ndarray:
    """The background of a record, from its library entry and its own water metadata."""
    return _shape(np.asarray(ppm, dtype=float), entry, float(meta["gain_outside"]), meta["gain_transitions_ppm"],
                  np.asarray(meta["warp_knots_ppm"], dtype=float), np.asarray(meta["warp_offsets"], dtype=float),
                  float(meta["tilt"]), float(meta["tilt_centre_ppm"]), float(meta["tilt_span_ppm"]))

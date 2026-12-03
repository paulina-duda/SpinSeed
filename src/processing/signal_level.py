#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""How much signal a CSF spectrum carries, as one number.

A probabilistic-quotient style level: the median, over six well-separated CSF
signals, of a signal's height divided by a reference height for it. A height is
the maximum in the signal's window minus the minimum within 0.03 ppm around the
window, so a smooth background under the signal cancels and an experimental
spectrum compares with a simulated one that has none. The median keeps one
unusual or absent metabolite from moving the level.
"""

from __future__ import annotations

import numpy as np

LEVEL_SIGNALS = {
    "lactate": (1.30, 1.37),
    "alanine": (1.46, 1.50),
    "acetate": (1.90, 1.94),
    "glutamine": (2.42, 2.48),
    "citrate": (2.52, 2.56),
    "creatinine": (3.03, 3.06),
}
LEVEL_MARGIN = 0.03


def _window(ppm, low, high):
    return (ppm >= low) & (ppm <= high)


def signal_heights(ppm, y) -> dict:
    ppm = np.asarray(ppm, dtype=float)
    y = np.asarray(y, dtype=float)
    out = {}
    for name, (low, high) in LEVEL_SIGNALS.items():
        around = _window(ppm, low - LEVEL_MARGIN, high + LEVEL_MARGIN)
        out[name] = float(y[_window(ppm, low, high)].max() - y[around].min())
    return out


def signal_level(heights: dict, reference: dict) -> float:
    return float(np.median([heights[name] / reference[name] for name in LEVEL_SIGNALS]))

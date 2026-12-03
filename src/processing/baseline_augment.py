#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import numpy as np


def _ensure_ascending(x, y):
    if x[0] <= x[-1]:
        return x, y, False
    return x[::-1], y[::-1], True


def resample_baseline(ppm_src, baseline_src, ppm_target):
    ppm_src = np.asarray(ppm_src, dtype=float)
    baseline_src = np.asarray(baseline_src, dtype=float)
    ppm_target = np.asarray(ppm_target, dtype=float)

    ppm_src_sorted, baseline_sorted, flipped_src = _ensure_ascending(ppm_src, baseline_src)
    ppm_t_sorted, _, flipped_tgt = _ensure_ascending(ppm_target, ppm_target)

    interp = np.interp(
        ppm_t_sorted,
        ppm_src_sorted,
        baseline_sorted,
        left=baseline_sorted[0],
        right=baseline_sorted[-1],
    )
    if flipped_tgt:
        interp = interp[::-1]
    return interp


def smooth_warp_curve(ppm_axis, strength, n_knots, rng):
    ppm_axis = np.asarray(ppm_axis, dtype=float)
    if n_knots < 3 or strength <= 0:
        return np.ones_like(ppm_axis)

    x_min = float(np.min(ppm_axis))
    x_max = float(np.max(ppm_axis))
    knots = np.linspace(x_min, x_max, n_knots)
    offsets = rng.normal(0.0, strength, size=n_knots)
    curve = np.interp(ppm_axis, knots, offsets)
    return 1.0 + curve


def augment_baseline(
    ppm_axis,
    baseline,
    rng,
    scale_range=(0.8, 1.2),
    warp_strength=0.05,
    warp_knots=8,
    noise_sigma=0.0,
    offset_prob=0.7,
    offset_range=(0.0, 0.0),
):
    baseline = np.asarray(baseline, dtype=float)

    scale = rng.uniform(scale_range[0], scale_range[1]) if scale_range else 1.0
    warped = baseline * smooth_warp_curve(ppm_axis, warp_strength, warp_knots, rng)
    warped = warped * scale

    if noise_sigma and noise_sigma > 0:
        warped = warped + rng.normal(0.0, noise_sigma, size=warped.shape[0])

    if offset_range and offset_prob > 0 and rng.random() < offset_prob:
        offset = rng.uniform(offset_range[0], offset_range[1])
        warped = warped + offset
    else:
        offset = 0.0

    return warped, {
        "baseline_scale": float(scale),
        "baseline_warp_strength": float(warp_strength),
        "baseline_noise_sigma": float(noise_sigma),
        "baseline_offset": float(offset),
    }

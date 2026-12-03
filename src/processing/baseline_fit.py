#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def baseline_asls(
    y,
    lam: float = 1e7,
    p: float = 0.005,
    niter: int = 10,
    weights=None,
):
    y = np.asarray(y, dtype=float)
    length = y.size
    if length < 3:
        return np.zeros_like(y)

    d2 = sparse.diags([1, -2, 1], [0, 1, 2], shape=(length - 2, length), format="csc")
    w = np.ones(length) if weights is None else np.asarray(weights, dtype=float)

    for _ in range(niter):
        w_mat = sparse.diags(w, 0, shape=(length, length), format="csc")
        z_mat = w_mat + lam * (d2.T @ d2)
        baseline = spsolve(z_mat, w * y)
        w = p * (y > baseline) + (1.0 - p) * (y < baseline)

    return baseline


def arpls_baseline(
    y,
    lam: float = 1e7,
    ratio: float = 1e-3,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate and subtract baseline using arPLS.

    arPLS is usually less sensitive than classic ASLS to the exact asymmetry
    parameter because it updates weights from the negative residual
    distribution.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("arPLS expects a one-dimensional spectrum.")
    if y.size < 3:
        baseline = np.zeros_like(y)
        return baseline, y.copy()
    if lam <= 0:
        raise ValueError("lam must be positive.")
    if not 0 < ratio < 1:
        raise ValueError("ratio must be in (0, 1).")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive.")

    n_points = y.size
    d2 = sparse.diags(
        [np.ones(n_points - 2), -2.0 * np.ones(n_points - 2), np.ones(n_points - 2)],
        [0, 1, 2],
        shape=(n_points - 2, n_points),
        format="csc",
    )
    penalty = lam * (d2.T @ d2)
    weights = np.ones(n_points, dtype=np.float64)
    baseline = np.zeros_like(y)

    eps = np.finfo(np.float64).eps
    for _ in range(max_iter):
        w_mat = sparse.diags(weights, 0, shape=(n_points, n_points), format="csc")
        baseline = spsolve(w_mat + penalty, weights * y)
        residual = y - baseline
        negative_residuals = residual[residual < 0]
        if negative_residuals.size == 0:
            break

        mean_negative = float(np.mean(negative_residuals))
        std_negative = float(np.std(negative_residuals))
        if std_negative <= eps:
            break

        exponent = 2.0 * (residual - (2.0 * std_negative - mean_negative)) / std_negative
        exponent = np.clip(exponent, -700.0, 700.0)
        new_weights = 1.0 / (1.0 + np.exp(exponent))

        relative_change = np.linalg.norm(new_weights - weights) / max(np.linalg.norm(weights), eps)
        weights = new_weights
        if relative_change < ratio:
            break

    corrected = y - baseline
    return baseline, corrected


def apply_baseline_correction(intensity, lam, p, niter, weights=None):
    baseline = baseline_asls(intensity, lam=lam, p=p, niter=niter, weights=weights)
    return intensity - baseline

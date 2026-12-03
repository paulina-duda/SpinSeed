"""Noise of CSF-G1: white complex FID noise processed like the experiments.

Acquisition of all 15 sources (acqus/procs, 2026-10-20): 16384 complex points
(TD 32768), SW 5506.60793 Hz, AQ 2.9753344 s, exponential window LB 0.5 Hz, zero
filling to SI 65536, OFFSET 10.2990-10.3025 ppm. The record's noise is the real part
of the FFT of a zero-filled, apodised white complex FID, on the source's spectral
grid, linearly interpolated onto the generation axis and scaled so that its expected
standard deviation on that axis is r x Rop (Rop: noise-free observed TSP maximum).

Assumptions, recorded in the manifest: the digital filter is taken as flat over the
generation axis, which lies 0.1 ppm inside the acquired band; the first FID point is
not rescaled. For the text exports the same processing is assumed (their axis matches
the B series exactly; their apodisation is not recorded).
"""
from __future__ import annotations

import numpy as np

SW_HZ = 5506.60792951542
TD_COMPLEX = 16384
SI = 65536
LB_HZ = 0.5
DWELL_S = 1.0 / SW_HZ
AQ_S = TD_COMPLEX * DWELL_S
WINDOW = np.exp(-np.pi * LB_HZ * np.arange(TD_COMPLEX) * DWELL_S)


def spectral_grid(offset_ppm: float, sf_mhz: float) -> np.ndarray:
    """Ascending ppm of the SI spectral points of a source (Bruker: OFFSET is the first, highest point)."""
    step = SW_HZ / sf_mhz / SI
    return offset_ppm - step * np.arange(SI)[::-1]


def processed_unit_noise(rng: np.random.Generator) -> np.ndarray:
    """Real spectrum of unit-variance complex white FID noise, ascending frequency (SI points)."""
    fid = rng.standard_normal(TD_COMPLEX) + 1j * rng.standard_normal(TD_COMPLEX)
    spectrum = np.fft.fftshift(np.fft.fft(fid * WINDOW, n=SI))
    return spectrum.real


def expected_sd(grid: np.ndarray, axis: np.ndarray) -> float:
    """Expected SD of the interpolated processed unit noise on `axis`, from the window alone.

    Var(Re S_k) = sum w^2 for unit-variance real and imaginary parts; neighbours on the
    zero-filled grid correlate by rho1 = sum w_t^2 cos(2 pi t / SI) / sum w^2. Linear
    interpolation at fraction f gives Var = sum w^2 ((1-f)^2 + f^2 + 2 f (1-f) rho1).
    """
    w2 = WINDOW ** 2
    rho1 = float(np.sum(w2 * np.cos(2 * np.pi * np.arange(TD_COMPLEX) / SI)) / np.sum(w2))
    idx = np.searchsorted(grid, axis, side="right") - 1
    idx = np.clip(idx, 0, grid.size - 2)
    f = (axis - grid[idx]) / (grid[idx + 1] - grid[idx])
    var = np.sum(w2) * ((1 - f) ** 2 + f ** 2 + 2 * f * (1 - f) * rho1)
    return float(np.sqrt(np.mean(var)))


def record_noise(rng: np.random.Generator, axis: np.ndarray, offset_ppm: float, sf_mhz: float,
                 sigma_target: float) -> tuple[np.ndarray, dict]:
    grid = spectral_grid(offset_ppm, sf_mhz)
    if axis.min() < grid[0] or axis.max() > grid[-1]:
        raise ValueError("generation axis leaves the acquired band; noise would be extrapolated")
    unit = processed_unit_noise(rng)
    sd0 = expected_sd(grid, axis)
    noise = np.interp(axis, grid, unit) * (sigma_target / sd0)
    return noise, {"sigma_target": float(sigma_target), "expected_unit_sd": sd0,
                   "realized_sd": float(noise.std()), "band_ppm": [float(grid[0]), float(grid[-1])],
                   "offset_ppm": float(offset_ppm), "sf_mhz": float(sf_mhz)}

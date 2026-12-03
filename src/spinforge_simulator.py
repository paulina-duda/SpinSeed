#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import sys
import numpy as np
import plotly.graph_objs as go
from plotly.offline import plot
from concurrent.futures import ProcessPoolExecutor
from scipy.special import wofz
from scipy.signal import hilbert
import os
import sqlite3
import h5py
import pandas as pd
import yaml
import random
import tempfile
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from processing.baseline_library import load_baseline_library
from processing.baseline_augment import resample_baseline, augment_baseline
from processing.baseline_fit import baseline_asls
from processing.water_library import load_water_library, load_water_library_metadata
from processing.water_scaling import WATER_STREAM, signal_scaled_water, water_stream
from processing.line_shape import line_shape_stream, load_line_shape_pairs
from spinforge_paths import expand_data_paths
from spinforge_provenance import run_provenance
from spinforge_h5 import spectrum_group_name

# --------------------------------------------------------------------------
# Default constants
# --------------------------------------------------------------------------
DEFAULT_FREQ_MHZ = 500.0
DEFAULT_STD_CONC = 1e6
DEFAULT_COUPLING = 7.0

# --------------------------------------------------------------------------
# 0) Read config
# --------------------------------------------------------------------------

def read_config(config_path: str) -> dict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)
    return expand_data_paths(config_data)

# --------------------------------------------------------------------------
# 1) Read spinbase.json
# --------------------------------------------------------------------------

def read_spinbase(json_path: str) -> dict:
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"spinbase file not found at {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def merge_spinbases(primary: dict, secondary: dict | None) -> dict:
    if not secondary:
        return primary
    merged = dict(primary)
    primary_metabolites = primary.get("metabolites", []) or []
    secondary_metabolites = secondary.get("metabolites", []) or []
    by_hmdb: dict[str, dict] = {}
    for metabolite in secondary_metabolites:
        hmdb_id = str(metabolite.get("hmdb_id", "")).strip().upper()
        if hmdb_id:
            by_hmdb[hmdb_id] = metabolite
    for metabolite in primary_metabolites:
        hmdb_id = str(metabolite.get("hmdb_id", "")).strip().upper()
        if hmdb_id:
            by_hmdb[hmdb_id] = metabolite
    merged["metabolites"] = list(by_hmdb.values())
    if "standards" not in merged:
        merged["standards"] = list(primary.get("standards", []) or [])
    return merged

# --------------------------------------------------------------------------
# 2) Voigt profile
# --------------------------------------------------------------------------

def voigt_profile(x: np.ndarray,
                  center: float,
                  amplitude: float,
                  gamma: float,
                  sigma: float) -> np.ndarray:
    z = ((x - center) + 1j * gamma) / (sigma * np.sqrt(2))
    return amplitude * np.real(wofz(z)) / (sigma * np.sqrt(2 * np.pi))


def apply_phase_distortion(profile: np.ndarray,
                           ppm_axis: np.ndarray,
                           phi0_deg: float = 0.0,
                           phi1_deg: float = 0.0,
                           pivot_ppm: float | None = None) -> np.ndarray:
    """
    Apply zero-order (phi0) and first-order (phi1) phase distortion to a 1D spectrum.

    phi1_deg is interpreted over the full spectral width relative to pivot_ppm:
      phase(ppm) = phi0 + phi1 * (ppm - pivot_ppm) / spectral_width
    """
    phi0 = float(phi0_deg)
    phi1 = float(phi1_deg)
    if abs(phi0) < 1e-15 and abs(phi1) < 1e-15:
        return np.asarray(profile, dtype=float)

    ppm_axis = np.asarray(ppm_axis, dtype=float)
    profile = np.asarray(profile, dtype=float)
    if pivot_ppm is None:
        pivot_ppm = float(0.5 * (np.min(ppm_axis) + np.max(ppm_axis)))
    spectral_width = float(np.max(ppm_axis) - np.min(ppm_axis))
    if spectral_width <= 0:
        spectral_width = 1.0

    analytic = hilbert(profile)
    phase_deg = phi0 + phi1 * ((ppm_axis - float(pivot_ppm)) / spectral_width)
    phase_rad = np.deg2rad(phase_deg)
    return np.real(analytic * np.exp(1j * phase_rad))


def _normalize_balance_factors(factors: np.ndarray) -> np.ndarray:
    factors = np.asarray(factors, dtype=float)
    mean_val = float(np.mean(factors)) if factors.size else 1.0
    if mean_val <= 0:
        return np.ones_like(factors)
    return factors / mean_val


def apply_local_ripple(profile: np.ndarray,
                       ppm_axis: np.ndarray,
                       center_ppm: float,
                       rel_amp: float,
                       freq: float,
                       width: float,
                       phase_deg: float = 0.0) -> np.ndarray:
    profile = np.asarray(profile, dtype=float)
    ppm_axis = np.asarray(ppm_axis, dtype=float)
    width = max(float(width), 1e-6)
    rel_amp = max(float(rel_amp), 0.0)
    if rel_amp <= 0:
        return profile
    carrier = np.sin(2.0 * np.pi * float(freq) * (ppm_axis - float(center_ppm)) + np.deg2rad(float(phase_deg)))
    envelope = np.exp(-((ppm_axis - float(center_ppm)) / width) ** 2)
    ripple = rel_amp * max(float(np.max(np.abs(profile))), 1e-12) * carrier * envelope
    return profile + ripple


def _parse_signal_whitelist_entry(entry: str) -> tuple[str, int] | None:
    text = str(entry).strip()
    if not text or ":" not in text:
        return None
    key, idx = text.rsplit(":", 1)
    key = key.strip()
    try:
        sig_idx = int(idx.strip())
    except (TypeError, ValueError):
        return None
    if not key:
        return None
    return key, sig_idx


def _select_subpeak_flip_indices(n_peaks: int, mode: str = "inner_pair") -> list[int]:
    n_peaks = int(n_peaks)
    if n_peaks <= 1:
        return []
    mode = str(mode).strip().lower()
    if mode == "inner_pair":
        if n_peaks >= 4:
            left = (n_peaks // 2) - 1
            right = n_peaks // 2
            keep = {left, right}
            return [idx for idx in range(n_peaks) if idx not in keep]
        if n_peaks == 3:
            return [0, 2]
        return [1]
    if mode == "outer_pair":
        if n_peaks >= 2:
            return [0, n_peaks - 1]
    if mode == "middle_single":
        return [n_peaks // 2]
    return []

# --------------------------------------------------------------------------
# 3) Summation of sub-peaks with partial phase distortion
# --------------------------------------------------------------------------

def generate_signal_from_subpeaks_phase(x: np.ndarray,
                                        signal_dict: dict,
                                        gamma_range: tuple,
                                        sigma_range: tuple,
                                        shift_random: float,
                                        freq_mhz: float,
                                        concentration: float,
                                        concentration_mode: str,
                                        override_nh: int | None = None,
                                        shift_override: float | None = None,
                                        gamma_override: float | None = None,
                                        sigma_override: float | None = None,
                                        partial_phase_chance: float = 0.2,
                                        max_phase_degs: float = 20.0,
                                        signal_phase_chance: float = 0.0,
                                        signal_phase0_range: tuple = (0.0, 0.0),
                                        signal_phase1_range: tuple = (0.0, 0.0),
                                        phase_pivot_ppm: float | None = None,
                                        multiplet_artifact_enabled: bool = False,
                                        multiplet_artifact_signal_prob: float = 0.0,
                                        multiplet_phase0_range: tuple = (0.0, 0.0),
                                        multiplet_phase1_range: tuple = (0.0, 0.0),
                                        multiplet_subpeak_flip_prob: float = 0.0,
                                        multiplet_subpeak_flip_phase0_range: tuple = (150.0, 210.0),
                                        multiplet_subpeak_flip_mode: str = "inner_pair",
                                        multiplet_flip_prob: float = 0.0,
                                        multiplet_flip_phase0_range: tuple = (150.0, 210.0),
                                        multiplet_subpeak_balance_sigma: float = 0.0,
                                        multiplet_ripple_prob: float = 0.0,
                                        multiplet_ripple_amp_range: tuple = (0.0, 0.0),
                                        multiplet_ripple_freq_range: tuple = (0.0, 0.0),
                                        multiplet_ripple_width_range: tuple = (0.0, 0.0),
                                        rng=None) -> tuple[np.ndarray, dict]:
    """
    Generates a sum of Voigt lines for each sub-peak.
    Optionally applies:
    - legacy sub-peak partial phase (zero-order only, approximate)
    - signal-level phase distortion (zero + first order) after summing the signal
    """
    rng = np.random if rng is None else rng
    signal_profile = np.zeros_like(x)
    concentration_mode = str(concentration_mode).strip().lower()

    positions = signal_dict.get("positions", [])
    heights = signal_dict.get("heights", [])
    subpeak_shifts_ppm = signal_dict.get("subpeak_shifts_ppm") or []
    base_intensity = signal_dict.get("intensity", 1.0)
    nH_val = signal_dict.get("nH", None)
    if override_nh is not None:
        nH_val = override_nh
    try:
        nH_val = int(nH_val) if nH_val is not None else None
        if nH_val is not None and nH_val <= 0:
            nH_val = None
    except (TypeError, ValueError):
        nH_val = None
    sum_heights = float(sum(heights)) if heights else 0.0
    if sum_heights == 0.0:
        sum_heights = 1.0

    # random gamma / sigma once per signal (or fixed if provided)
    if gamma_override is None:
        gamma = rng.uniform(*gamma_range)
    else:
        gamma = float(gamma_override)
    if sigma_override is None:
        sigma = rng.uniform(*sigma_range)
    else:
        sigma = float(sigma_override)

    # random overall shift in ppm (or fixed if provided)
    if shift_override is None:
        random_shift = rng.uniform(-shift_random, shift_random)
    else:
        random_shift = float(shift_override)

    multiplet_artifact_applied = bool(
        multiplet_artifact_enabled and len(positions) >= 2 and rng.random() < multiplet_artifact_signal_prob
    )
    if multiplet_artifact_applied and float(multiplet_subpeak_balance_sigma) > 0.0 and len(heights) >= 2:
        balance_factors = _normalize_balance_factors(
            rng.lognormal(mean=0.0, sigma=float(multiplet_subpeak_balance_sigma), size=len(heights))
        )
        effective_heights = [float(h) * float(f) for h, f in zip(heights, balance_factors)]
    else:
        balance_factors = np.ones(len(heights), dtype=float)
        effective_heights = [float(h) for h in heights]

    effective_sum_heights = float(sum(effective_heights)) if effective_heights else sum_heights
    if effective_sum_heights == 0.0:
        effective_sum_heights = 1.0

    subpeak_phases_deg: list[float] = []
    multiplet_subpeak_flip_applied = False
    multiplet_subpeak_flip_indices = _select_subpeak_flip_indices(
        len(positions),
        mode=multiplet_subpeak_flip_mode,
    ) if multiplet_artifact_applied else []
    if multiplet_artifact_applied and multiplet_subpeak_flip_indices and rng.random() < multiplet_subpeak_flip_prob:
        multiplet_subpeak_flip_applied = True
        multiplet_subpeak_flip_phase0_deg = float(rng.uniform(*multiplet_subpeak_flip_phase0_range))
    else:
        multiplet_subpeak_flip_phase0_deg = 0.0

    for peak_idx, (pp, hh) in enumerate(zip(positions, effective_heights)):
        local_subpeak_shift = 0.0
        if peak_idx < len(subpeak_shifts_ppm):
            try:
                local_subpeak_shift = float(subpeak_shifts_ppm[peak_idx])
            except (TypeError, ValueError):
                local_subpeak_shift = 0.0
        shifted_center = pp + random_shift + local_subpeak_shift
        if concentration_mode == "integral":
            if nH_val is not None:
                target_integral = concentration * float(nH_val)
            else:
                # fallback: preserve legacy scaling when nH is missing
                target_integral = concentration * base_intensity * effective_sum_heights
            amplitude = hh * (target_integral / effective_sum_heights)
        else:
            amplitude = hh * concentration * base_intensity

        # Generate the Voigt line (real)
        line = voigt_profile(x, shifted_center, amplitude, gamma, sigma)

        if multiplet_subpeak_flip_applied and peak_idx in multiplet_subpeak_flip_indices:
            line = apply_phase_distortion(
                line,
                x,
                phi0_deg=multiplet_subpeak_flip_phase0_deg,
                phi1_deg=0.0,
                pivot_ppm=shifted_center,
            )
            subpeak_phases_deg.append(float(multiplet_subpeak_flip_phase0_deg))
            signal_profile += line
            continue

        # Decide if we apply a random phase to this sub-peak
        if rng.random() < partial_phase_chance:
            # up to +/- max_phase_degs
            phase_radians = rng.uniform(-np.radians(max_phase_degs), np.radians(max_phase_degs))
            subpeak_phases_deg.append(float(np.degrees(phase_radians)))
            # convert real -> complex
            complex_line = line.astype(np.complex128)
            # apply a constant phase shift
            complex_line *= np.exp(1j * phase_radians)
            # add real part to ppm_axis_profile
            signal_profile += np.real(complex_line)
        else:
            # no phase shift
            subpeak_phases_deg.append(0.0)
            signal_profile += line

    signal_phase_applied = bool(rng.random() < signal_phase_chance)
    if signal_phase_applied:
        phi0_deg = float(rng.uniform(*signal_phase0_range))
        phi1_deg = float(rng.uniform(*signal_phase1_range))
        signal_profile = apply_phase_distortion(
            signal_profile,
            x,
            phi0_deg=phi0_deg,
            phi1_deg=phi1_deg,
            pivot_ppm=phase_pivot_ppm,
        )
    else:
        phi0_deg = 0.0
        phi1_deg = 0.0

    if multiplet_artifact_applied:
        multiplet_flip_applied = bool(rng.random() < multiplet_flip_prob)
        if multiplet_flip_applied:
            multiplet_phi0_deg = float(rng.uniform(*multiplet_flip_phase0_range))
        else:
            multiplet_phi0_deg = float(rng.uniform(*multiplet_phase0_range))
        multiplet_phi1_deg = float(rng.uniform(*multiplet_phase1_range))
        signal_profile = apply_phase_distortion(
            signal_profile,
            x,
            phi0_deg=multiplet_phi0_deg,
            phi1_deg=multiplet_phi1_deg,
            pivot_ppm=phase_pivot_ppm,
        )
        signal_center = float(np.mean(positions)) + float(random_shift) if positions else float(random_shift)
        multiplet_ripple_applied = bool(rng.random() < multiplet_ripple_prob)
        if multiplet_ripple_applied:
            ripple_amp = float(rng.uniform(*multiplet_ripple_amp_range))
            ripple_freq = float(rng.uniform(*multiplet_ripple_freq_range))
            ripple_width = float(rng.uniform(*multiplet_ripple_width_range))
            ripple_phase_deg = float(rng.uniform(-180.0, 180.0))
            signal_profile = apply_local_ripple(
                signal_profile,
                x,
                center_ppm=signal_center,
                rel_amp=ripple_amp,
                freq=ripple_freq,
                width=ripple_width,
                phase_deg=ripple_phase_deg,
            )
        else:
            ripple_amp = 0.0
            ripple_freq = 0.0
            ripple_width = 0.0
            ripple_phase_deg = 0.0
    else:
        multiplet_flip_applied = False
        multiplet_phi0_deg = 0.0
        multiplet_phi1_deg = 0.0
        multiplet_ripple_applied = False
        ripple_amp = 0.0
        ripple_freq = 0.0
        ripple_width = 0.0
        ripple_phase_deg = 0.0

    signal_meta = {
        "effective_concentration_mode": concentration_mode,
        "amplitude_rule": "nH" if concentration_mode == "integral" and nH_val is not None else "legacy_weight",
        "shift_ppm": float(random_shift),
        "subpeak_shifts_ppm": [float(x) for x in subpeak_shifts_ppm] if subpeak_shifts_ppm else [],
        "gamma": float(gamma),
        "sigma": float(sigma),
        "phase0_deg": float(phi0_deg),
        "phase1_deg": float(phi1_deg),
        "phase_applied": signal_phase_applied,
        "phase_pivot_ppm": float(phase_pivot_ppm) if phase_pivot_ppm is not None else None,
        "subpeak_phase0_deg": subpeak_phases_deg,
        "multiplet_artifact_applied": multiplet_artifact_applied,
        "multiplet_subpeak_flip_applied": multiplet_subpeak_flip_applied,
        "multiplet_subpeak_flip_indices": [int(x) for x in multiplet_subpeak_flip_indices],
        "multiplet_subpeak_flip_phase0_deg": float(multiplet_subpeak_flip_phase0_deg),
        "multiplet_subpeak_flip_mode": str(multiplet_subpeak_flip_mode),
        "multiplet_flip_applied": multiplet_flip_applied,
        "multiplet_phase0_deg": float(multiplet_phi0_deg),
        "multiplet_phase1_deg": float(multiplet_phi1_deg),
        "multiplet_subpeak_balance_factors": [float(x) for x in balance_factors.tolist()],
        "multiplet_ripple_applied": multiplet_ripple_applied,
        "multiplet_ripple_amp": float(ripple_amp),
        "multiplet_ripple_freq": float(ripple_freq),
        "multiplet_ripple_width": float(ripple_width),
        "multiplet_ripple_phase_deg": float(ripple_phase_deg),
    }
    return signal_profile, signal_meta


def metabolite_max_peak_scale(metabolite_obj: dict) -> float:
    """
    Returns the maximum per-metabolite scale based on spinbase intensities.
    This lets us map a target peak height range to the actual spectrum scale.
    """
    max_scale = 0.0
    for sig in metabolite_obj.get("signals", []):
        base_intensity = sig.get("intensity", 1.0)
        heights = sig.get("heights", [])
        max_height = max(heights) if heights else 1.0
        max_scale = max(max_scale, base_intensity * max_height)
    return max_scale if max_scale > 0 else 1.0

# --------------------------------------------------------------------------
# 4) Worker function (for parallel processing)
# --------------------------------------------------------------------------

def worker_generate_signal(item) -> tuple[str | None, np.ndarray, dict]:
    """
    A top-level function to avoid pickling issues.
    Returns (hmdb_id, profile).
    """
    hmdb_id, args, task_seed = item
    (x_axis,
     signal_dict,
     gamma_range,
     sigma_range,
     shift_random,
     freq_mhz,
     concentration,
     concentration_mode,
     override_nh,
     shift_override,
     gamma_override,
     sigma_override,
     partial_phase_chance,
     max_phase_degs,
     signal_phase_chance,
     signal_phase0_range,
     signal_phase1_range,
     phase_pivot_ppm,
     multiplet_artifact_enabled,
     multiplet_artifact_signal_prob,
     multiplet_phase0_range,
     multiplet_phase1_range,
     multiplet_subpeak_flip_prob,
     multiplet_subpeak_flip_phase0_range,
     multiplet_subpeak_flip_mode,
     multiplet_flip_prob,
     multiplet_flip_phase0_range,
     multiplet_subpeak_balance_sigma,
     multiplet_ripple_prob,
     multiplet_ripple_amp_range,
     multiplet_ripple_freq_range,
     multiplet_ripple_width_range) = args

    profile, signal_meta = generate_signal_from_subpeaks_phase(
        x=x_axis,
        rng=np.random.default_rng(task_seed),
        signal_dict=signal_dict,
        gamma_range=gamma_range,
        sigma_range=sigma_range,
        shift_random=shift_random,
        freq_mhz=freq_mhz,
        concentration=concentration,
        concentration_mode=concentration_mode,
        override_nh=override_nh,
        shift_override=shift_override,
        gamma_override=gamma_override,
        sigma_override=sigma_override,
        partial_phase_chance=partial_phase_chance,
        max_phase_degs=max_phase_degs,
        signal_phase_chance=signal_phase_chance,
        signal_phase0_range=signal_phase0_range,
        signal_phase1_range=signal_phase1_range,
        phase_pivot_ppm=phase_pivot_ppm,
        multiplet_artifact_enabled=multiplet_artifact_enabled,
        multiplet_artifact_signal_prob=multiplet_artifact_signal_prob,
        multiplet_phase0_range=multiplet_phase0_range,
        multiplet_phase1_range=multiplet_phase1_range,
        multiplet_subpeak_flip_prob=multiplet_subpeak_flip_prob,
        multiplet_subpeak_flip_phase0_range=multiplet_subpeak_flip_phase0_range,
        multiplet_subpeak_flip_mode=multiplet_subpeak_flip_mode,
        multiplet_flip_prob=multiplet_flip_prob,
        multiplet_flip_phase0_range=multiplet_flip_phase0_range,
        multiplet_subpeak_balance_sigma=multiplet_subpeak_balance_sigma,
        multiplet_ripple_prob=multiplet_ripple_prob,
        multiplet_ripple_amp_range=multiplet_ripple_amp_range,
        multiplet_ripple_freq_range=multiplet_ripple_freq_range,
        multiplet_ripple_width_range=multiplet_ripple_width_range,
    )
    signal_meta["rng_seed"] = int(task_seed)
    return hmdb_id, profile, signal_meta

# --------------------------------------------------------------------------
# 5) Main simulation function (generates a single spectrum)
# --------------------------------------------------------------------------

def simulate_spectrum(spinbase_data: dict,
                      metabolites_with_conc: list[tuple[str, float]],
                      standard_alias: str = "TSP-d4",
                      standard_concentration: float = DEFAULT_STD_CONC,
                      standard_scale_factor: float = 1.0,
                      csf_anchor_nh: dict[str, tuple[float | None, int | None, float | None]] | None = None,
                      signal_manual_positions: dict[tuple[str, int], float] | None = None,
                      signal_intensity_scales: dict[tuple[str, int], float] | None = None,
                      freq_mhz: float = DEFAULT_FREQ_MHZ,
                      ppm_min: float = -1.0,
                      ppm_max: float = 11.0,
                      n_points: int = 65000,
                      gamma_range: tuple = (0.0002, 0.001),
                      sigma_range: tuple = (0.002, 0.003),
                      shift_random: float = 0.005,
                      intra_signal_shift_range: tuple = (0.0, 0.0),
                      noise_level: float = 0.0002,
                      noise_colored_strength: float = 0.0,
                      noise_colored_window: int = 31,
                      parallel: bool = True,
                      use_realistic_baseline=False,
                      partial_phase_chance=0.2,
                      max_phase_degs=20.0,
                      signal_phase_chance: float = 0.0,
                      signal_phase0_range: tuple = (0.0, 0.0),
                      signal_phase1_range: tuple = (0.0, 0.0),
                      multiplet_artifact_signal_prob: float = 0.0,
                      multiplet_phase0_range: tuple = (0.0, 0.0),
                      multiplet_phase1_range: tuple = (0.0, 0.0),
                      multiplet_subpeak_flip_prob: float = 0.0,
                      multiplet_subpeak_flip_phase0_range: tuple = (150.0, 210.0),
                      multiplet_subpeak_flip_mode: str = "inner_pair",
                      multiplet_flip_prob: float = 0.0,
                      multiplet_flip_phase0_range: tuple = (150.0, 210.0),
                      multiplet_subpeak_balance_sigma: float = 0.0,
                      multiplet_ripple_prob: float = 0.0,
                      multiplet_ripple_amp_range: tuple = (0.0, 0.0),
                      multiplet_ripple_freq_range: tuple = (0.0, 0.0),
                      multiplet_ripple_width_range: tuple = (0.0, 0.0),
                      multiplet_artifact_min_peaks: int = 2,
                      multiplet_artifact_name_whitelist: list[str] | None = None,
                      multiplet_artifact_hmdb_whitelist: list[str] | None = None,
                      multiplet_artifact_signal_whitelist: list[str] | None = None,
                      global_phase0_range: tuple = (0.0, 0.0),
                      global_phase1_range: tuple = (0.0, 0.0),
                      phase_pivot_ppm: float | None = None,
                      normalize_peak_heights: bool = True,
                      concentration_mode: str = "peak",
                      use_nh_amplitude: bool = False,
                      return_profiles: bool = False,
                      return_standard_signals: bool = False,
                      max_workers: int | None = None) -> tuple:
    """
    Generates a 1D NMR spectrum summing signals from any number of metabolites.
    Each signal can have local phase distortion and the full spectrum can have
    global phase distortion.
    Baseline can be added from the library in the main pipeline if enabled.

    Returns (ppm_axis, final_spectrum, metabolite_metrics).
    """

    ppm_axis = np.linspace(ppm_min, ppm_max, n_points)
    final_spectrum = np.zeros_like(ppm_axis)

    # Collect tasks for each signal
    worker_args_list = []
    metabolite_sums: dict[str, np.ndarray] = {}
    metabolite_signals: dict[str, list[dict]] = {}
    metabolite_anchors: dict[str, float | None] = {}
    metabolite_anchor_shifted: dict[str, float] = {}
    standard_signals: list[dict] = []

    concentration_mode = str(concentration_mode).strip().lower()
    if concentration_mode not in {"peak", "integral"}:
        raise ValueError(f"Unsupported concentration_mode: {concentration_mode}")
    if concentration_mode == "integral" and normalize_peak_heights:
        normalize_peak_heights = False
    multiplet_artifact_name_whitelist = multiplet_artifact_name_whitelist or []
    multiplet_artifact_hmdb_whitelist = multiplet_artifact_hmdb_whitelist or []
    multiplet_artifact_signal_whitelist = multiplet_artifact_signal_whitelist or []

    # a) Metabolites
    for meta_dict in metabolites_with_conc:
        parsed = _parse_metabolite_entry(meta_dict)
        if not parsed:
            continue
        hmdb_id, conc, _ = parsed

        metabolite_obj = None
        for m in spinbase_data.get("metabolites", []):
            if m.get("hmdb_id", "").lower() == hmdb_id.lower():
                metabolite_obj = m
                break
        if not metabolite_obj or not metabolite_obj.get("signals"):
            raise ValueError(f"Missing reference or signals for {hmdb_id}")
        for signal in metabolite_obj["signals"]:
            positions = signal.get("positions", [])
            heights = signal.get("heights", [])
            if not positions or len(positions) != len(heights):
                raise ValueError(f"Empty or mismatched reference lines for {hmdb_id}")
        metabolite_anchors[hmdb_id] = metabolite_obj.get("anchor")
        peak_height_normalization = 1.0
        if normalize_peak_heights:
            peak_height_normalization = metabolite_max_peak_scale(metabolite_obj)
            conc = conc / peak_height_normalization
        if "signals" in metabolite_obj:
            metabolite_name_norm = str(metabolite_obj.get("name", "")).strip().lower()
            hmdb_id_norm = str(hmdb_id).strip().upper()
            anchor = None
            nh_override = None
            metabolite_shift_ppm = 0.0
            if csf_anchor_nh and hmdb_id in csf_anchor_nh:
                row_meta = csf_anchor_nh[hmdb_id]
                if isinstance(row_meta, (list, tuple)):
                    if len(row_meta) >= 1:
                        anchor = row_meta[0]
                    if len(row_meta) >= 2:
                        nh_override = row_meta[1]
                    if len(row_meta) >= 3:
                        try:
                            shift_candidate = float(row_meta[2])
                            if np.isfinite(shift_candidate):
                                metabolite_shift_ppm = shift_candidate
                            else:
                                metabolite_shift_ppm = 0.0
                        except (TypeError, ValueError):
                            metabolite_shift_ppm = 0.0
            # prefer spinbase anchor for signal position mapping if present
            anchor_for_mapping = metabolite_obj.get("anchor")
            if anchor_for_mapping is None:
                anchor_for_mapping = anchor
            # find anchor signal/position index once (based on original positions)
            anchor_sig_idx = None
            anchor_pos_idx = None
            if anchor_for_mapping is not None:
                try:
                    anchor_f = float(anchor_for_mapping)
                except (TypeError, ValueError):
                    anchor_f = None
                if anchor_f is not None:
                    best_delta = None
                    for sidx, sig in enumerate(metabolite_obj["signals"]):
                        positions = sig.get("positions") or []
                        for pidx, pos in enumerate(positions):
                            try:
                                pos_f = float(pos)
                            except (TypeError, ValueError):
                                continue
                            delta = abs(pos_f - anchor_f)
                            if best_delta is None or delta < best_delta:
                                best_delta = delta
                                anchor_sig_idx = sidx
                                anchor_pos_idx = pidx
            # choose the signal closest to anchor for override_nh
            best_sig_idx = None
            if anchor_for_mapping is not None:
                best_delta = None
                for idx, sig in enumerate(metabolite_obj["signals"]):
                    center = sig.get("center")
                    if center is None:
                        positions = sig.get("positions") or []
                        if positions:
                            center = float(sum(positions)) / len(positions)
                    try:
                        delta = abs(float(center) - float(anchor_for_mapping))
                    except (TypeError, ValueError):
                        continue
                    if best_delta is None or delta < best_delta:
                        best_delta = delta
                        best_sig_idx = idx
            for idx, sig in enumerate(metabolite_obj["signals"]):
                override_nh = None
                if use_nh_amplitude and nh_override is not None and best_sig_idx is not None:
                    if idx == best_sig_idx:
                        override_nh = nh_override
                signal_scale_factor = 1.0
                if signal_intensity_scales:
                    signal_scale_factor = float(signal_intensity_scales.get((hmdb_id_norm, idx), 1.0))
                signal_scale_factor = max(0.0, signal_scale_factor)
                signal_conc = float(conc) * signal_scale_factor
                signal_center = _signal_reference_ppm(sig)
                signal_manual_target_ppm = None
                signal_manual_shift_ppm = 0.0
                effective_metabolite_shift_ppm = metabolite_shift_ppm
                manual_key = (hmdb_id_norm, idx)
                if signal_manual_positions and manual_key in signal_manual_positions and signal_center is not None:
                    signal_manual_target_ppm = float(signal_manual_positions[manual_key])
                    signal_manual_shift_ppm = float(signal_manual_target_ppm - float(signal_center))
                    effective_metabolite_shift_ppm = 0.0
                gamma_val = np.random.uniform(*gamma_range)
                sigma_val = np.random.uniform(*sigma_range)
                shift_val = (
                    np.random.uniform(-shift_random, shift_random)
                    + effective_metabolite_shift_ppm
                    + signal_manual_shift_ppm
                )
                worker_sig = dict(sig)
                if not use_nh_amplitude:
                    # One amplitude rule for every signal; nH stays in the saved
                    # metadata but does not scale the line. See BACKLOG.md B1.
                    worker_sig.pop("nH", None)
                shifted_sig = dict(sig)
                shifted_sig["signal_index"] = int(idx)
                # The divisor comes from SpinBase, which a consumer need not have;
                # without it the saved concentration cannot rebuild the line.
                shifted_sig["peak_height_normalization"] = float(peak_height_normalization)
                shifted_sig["shift_ppm"] = float(shift_val)
                shifted_sig["metabolite_shift_ppm"] = float(metabolite_shift_ppm)
                shifted_sig["effective_metabolite_shift_ppm"] = float(effective_metabolite_shift_ppm)
                shifted_sig["signal_manual_shift_ppm"] = float(signal_manual_shift_ppm)
                shifted_sig["signal_manual_target_ppm"] = (
                    float(signal_manual_target_ppm) if signal_manual_target_ppm is not None else None
                )
                shifted_sig["manual_signal_scale_factor"] = float(signal_scale_factor)
                shifted_sig["manual_signal_scale_percent"] = float(signal_scale_factor * 100.0)
                if "positions" in sig:
                    raw_positions = [float(p) for p in sig.get("positions", [])]
                    intra_min, intra_max = float(intra_signal_shift_range[0]), float(intra_signal_shift_range[1])
                    if len(raw_positions) > 1 and (abs(intra_max - intra_min) > 0.0):
                        subpeak_shifts = [
                            float(np.random.uniform(intra_min, intra_max))
                            for _ in raw_positions
                        ]
                    else:
                        subpeak_shifts = [0.0 for _ in raw_positions]
                    worker_sig["subpeak_shifts_ppm"] = [float(x) for x in subpeak_shifts]
                    shifted_sig["subpeak_shifts_ppm"] = [float(x) for x in subpeak_shifts]
                    shifted_positions = [
                        float(p) + shift_val + float(local_shift)
                        for p, local_shift in zip(raw_positions, subpeak_shifts)
                    ]
                    shifted_sig["positions"] = shifted_positions
                    if anchor_sig_idx is not None and anchor_pos_idx is not None and idx == anchor_sig_idx:
                        if 0 <= anchor_pos_idx < len(shifted_positions):
                            metabolite_anchor_shifted[hmdb_id] = shifted_positions[anchor_pos_idx]
                if "center" in sig and sig.get("center") is not None:
                    try:
                        shifted_sig["center"] = float(sig.get("center")) + shift_val
                    except (TypeError, ValueError):
                        pass
                metabolite_signals.setdefault(hmdb_id, []).append(shifted_sig)
                positions = sig.get("positions") or []
                whitelist_match = True
                if (
                    multiplet_artifact_signal_whitelist
                    or multiplet_artifact_name_whitelist
                    or multiplet_artifact_hmdb_whitelist
                ):
                    whitelist_match = False
                    for entry in multiplet_artifact_signal_whitelist:
                        parsed_entry = _parse_signal_whitelist_entry(entry)
                        if parsed_entry is None:
                            continue
                        key, sig_idx = parsed_entry
                        key_norm_name = key.strip().lower()
                        key_norm_hmdb = key.strip().upper()
                        if sig_idx == idx and (key_norm_name == metabolite_name_norm or key_norm_hmdb == hmdb_id_norm):
                            whitelist_match = True
                            break
                    if not whitelist_match and (
                        metabolite_name_norm in multiplet_artifact_name_whitelist
                        or hmdb_id_norm in multiplet_artifact_hmdb_whitelist
                    ):
                        whitelist_match = True
                multiplet_artifact_enabled = bool(
                    whitelist_match and len(positions) >= multiplet_artifact_min_peaks
                )
                args = (
                    ppm_axis,
                    worker_sig,
                    gamma_range,
                    sigma_range,
                    shift_random,
                    freq_mhz,
                    signal_conc,
                    concentration_mode,
                    override_nh,
                    shift_val,
                    gamma_val,
                    sigma_val,
                    partial_phase_chance,
                    max_phase_degs,
                    signal_phase_chance,
                    signal_phase0_range,
                    signal_phase1_range,
                    phase_pivot_ppm,
                    multiplet_artifact_enabled,
                    multiplet_artifact_signal_prob,
                    multiplet_phase0_range,
                    multiplet_phase1_range,
                    multiplet_subpeak_flip_prob,
                    multiplet_subpeak_flip_phase0_range,
                    multiplet_subpeak_flip_mode,
                    multiplet_flip_prob,
                    multiplet_flip_phase0_range,
                    multiplet_subpeak_balance_sigma,
                    multiplet_ripple_prob,
                    multiplet_ripple_amp_range,
                    multiplet_ripple_freq_range,
                    multiplet_ripple_width_range,
                )
                worker_args_list.append((hmdb_id, args))

    # b) Standard
    if standard_alias:
        std_obj = None
        for std in spinbase_data.get("standards", []):
            if std["alias"].lower() == standard_alias.lower():
                std_obj = std
                break
        if not std_obj:
            print(f"[WARN] Standard alias '{standard_alias}' not found in spinbase. Skipping standard.")
        else:
            std_alias_norm = str(std_obj.get("alias", standard_alias)).strip().upper()
            for sig_idx, sig in enumerate(std_obj.get("signals", [])):
                gamma_val = np.random.uniform(*gamma_range)
                sigma_val = np.random.uniform(*sigma_range)
                shift_val = np.random.uniform(-shift_random, shift_random)
                signal_scale_factor = 1.0
                if signal_intensity_scales:
                    signal_scale_factor = float(signal_intensity_scales.get((std_alias_norm, sig_idx), 1.0))
                signal_scale_factor = max(0.0, signal_scale_factor)
                signal_conc = float(standard_concentration) * float(standard_scale_factor) * signal_scale_factor
                worker_sig = dict(sig)
                if not use_nh_amplitude:
                    worker_sig.pop("nH", None)
                shifted_sig = dict(sig)
                shifted_sig["shift_ppm"] = float(shift_val)
                shifted_sig["manual_standard_scale_factor"] = float(standard_scale_factor)
                shifted_sig["manual_standard_scale_percent"] = float(standard_scale_factor * 100.0)
                shifted_sig["manual_signal_scale_factor"] = float(signal_scale_factor)
                shifted_sig["manual_signal_scale_percent"] = float(signal_scale_factor * 100.0)
                if "positions" in sig:
                    raw_positions = [float(p) for p in sig.get("positions", [])]
                    intra_min, intra_max = float(intra_signal_shift_range[0]), float(intra_signal_shift_range[1])
                    if len(raw_positions) > 1 and (abs(intra_max - intra_min) > 0.0):
                        subpeak_shifts = [
                            float(np.random.uniform(intra_min, intra_max))
                            for _ in raw_positions
                        ]
                    else:
                        subpeak_shifts = [0.0 for _ in raw_positions]
                    worker_sig["subpeak_shifts_ppm"] = [float(x) for x in subpeak_shifts]
                    shifted_sig["subpeak_shifts_ppm"] = [float(x) for x in subpeak_shifts]
                    shifted_sig["positions"] = [
                        float(p) + shift_val + float(local_shift)
                        for p, local_shift in zip(raw_positions, subpeak_shifts)
                    ]
                if "center" in sig and sig.get("center") is not None:
                    try:
                        shifted_sig["center"] = float(sig.get("center")) + shift_val
                    except (TypeError, ValueError):
                        pass
                standard_signals.append(shifted_sig)
                args = (
                    ppm_axis,
                    worker_sig,
                    gamma_range,
                    sigma_range,
                    shift_random,
                    freq_mhz,
                    signal_conc,
                    concentration_mode,
                    None,
                    shift_val,
                    gamma_val,
                    sigma_val,
                    partial_phase_chance,
                    max_phase_degs,
                    signal_phase_chance,
                    signal_phase0_range,
                    signal_phase1_range,
                    phase_pivot_ppm,
                    False,
                    0.0,
                    (0.0, 0.0),
                    (0.0, 0.0),
                    0.0,
                    (150.0, 210.0),
                    "inner_pair",
                    0.0,
                    (150.0, 210.0),
                    0.0,
                    0.0,
                    (0.0, 0.0),
                    (0.0, 0.0),
                    (0.0, 0.0),
                )
                worker_args_list.append((None, args))

    if not worker_args_list:
        print("[INFO] No signals to simulate. Returning empty spectrum.")
        if return_profiles and return_standard_signals:
            return ppm_axis, final_spectrum, {}, {}, []
        if return_profiles:
            return ppm_axis, final_spectrum, {}, {}
        if return_standard_signals:
            return ppm_axis, final_spectrum, {}, []
        return ppm_axis, final_spectrum, {}

    # Assign streams in the parent, before scheduling; serial uses the same tasks.
    worker_args_list = [
        (hmdb_id, args, int(np.random.randint(0, 2**63 - 1)))
        for hmdb_id, args in worker_args_list
    ]
    # 3) Parallel or sequential sum
    if parallel:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(worker_generate_signal, worker_args_list))
    else:
        results = [worker_generate_signal(a) for a in worker_args_list]

    # Sum up partial profiles
    standard_signal_idx = 0
    metabolite_signal_idx: dict[str, int] = {}
    for hmdb_id, partial_profile, signal_meta in results:
        final_spectrum += partial_profile
        if hmdb_id:
            if hmdb_id not in metabolite_sums:
                metabolite_sums[hmdb_id] = np.zeros_like(partial_profile)
            metabolite_sums[hmdb_id] += partial_profile
            idx = metabolite_signal_idx.get(hmdb_id, 0)
            if hmdb_id in metabolite_signals and idx < len(metabolite_signals[hmdb_id]):
                metabolite_signals[hmdb_id][idx].update(signal_meta)
            metabolite_signal_idx[hmdb_id] = idx + 1
        else:
            if standard_signal_idx < len(standard_signals):
                standard_signals[standard_signal_idx].update(signal_meta)
            standard_signal_idx += 1

    global_phase0_deg = float(np.random.uniform(*global_phase0_range))
    global_phase1_deg = float(np.random.uniform(*global_phase1_range))
    final_spectrum = apply_phase_distortion(
        final_spectrum,
        ppm_axis,
        phi0_deg=global_phase0_deg,
        phi1_deg=global_phase1_deg,
        pivot_ppm=phase_pivot_ppm,
    )

    # Add noise
    max_signal = np.max(np.abs(final_spectrum))
    if max_signal < 1e-12:
        max_signal = 1.0
    noise_scale = noise_level * max_signal
    noise = np.random.normal(0.0, noise_scale, n_points)
    colored_strength = float(noise_colored_strength)
    if colored_strength > 0:
        win = int(noise_colored_window)
        if win < 3:
            win = 3
        if win % 2 == 0:
            win += 1
        kernel = np.ones(win, dtype=float) / float(win)
        colored = np.convolve(noise, kernel, mode="same")
        # normalize colored noise to same std as white
        cstd = float(np.std(colored))
        if cstd > 0:
            colored = colored * (float(np.std(noise)) / cstd)
        noise = (1.0 - colored_strength) * noise + colored_strength * colored
    final_spectrum += noise

    metabolite_metrics = {}
    for hmdb_id, profile in metabolite_sums.items():
        profile = apply_phase_distortion(
            profile,
            ppm_axis,
            phi0_deg=global_phase0_deg,
            phi1_deg=global_phase1_deg,
            pivot_ppm=phase_pivot_ppm,
        )
        integral_val = float(np.trapezoid(profile, ppm_axis))
        metabolite_metrics[hmdb_id] = {
            "peak_max": float(np.max(np.abs(profile))),
            "integral": integral_val,
            "signals_shifted": metabolite_signals.get(hmdb_id, []),
            "anchor": metabolite_anchors.get(hmdb_id),
            "anchor_shifted": metabolite_anchor_shifted.get(hmdb_id),
        }
    if metabolite_sums:
        for hmdb_id, prof in list(metabolite_sums.items()):
            metabolite_sums[hmdb_id] = apply_phase_distortion(
                prof,
                ppm_axis,
                phi0_deg=global_phase0_deg,
                phi1_deg=global_phase1_deg,
                pivot_ppm=phase_pivot_ppm,
            )
    # Every signal carries the realized global phase, not only the range it was
    # drawn from, so a consumer can rebuild the stored profile without a standard.
    for signals in metabolite_signals.values():
        for sig in signals:
            sig["global_phase0_deg"] = float(global_phase0_deg)
            sig["global_phase1_deg"] = float(global_phase1_deg)
            sig["global_phase_pivot_ppm"] = float(phase_pivot_ppm) if phase_pivot_ppm is not None else None
    if standard_signals:
        for sig in standard_signals:
            sig["global_phase0_deg"] = float(global_phase0_deg)
            sig["global_phase1_deg"] = float(global_phase1_deg)
            sig["global_phase_pivot_ppm"] = float(phase_pivot_ppm) if phase_pivot_ppm is not None else None
    if return_profiles and return_standard_signals:
        return ppm_axis, final_spectrum, metabolite_metrics, metabolite_sums, standard_signals
    if return_profiles:
        return ppm_axis, final_spectrum, metabolite_metrics, metabolite_sums
    if return_standard_signals:
        return ppm_axis, final_spectrum, metabolite_metrics, standard_signals
    return ppm_axis, final_spectrum, metabolite_metrics

# --------------------------------------------------------------------------
# 6) Plotting
# --------------------------------------------------------------------------

def plot_spectrum(ppm_axis: np.ndarray,
                  spectrum: np.ndarray,
                  title: str = "Simulated NMR Spectrum",
                  baseline: np.ndarray | None = None) -> None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ppm_axis, y=spectrum, mode='lines', name='NMR'))
    if baseline is not None:
        fig.add_trace(go.Scatter(x=ppm_axis, y=baseline, mode='lines',
                                 name='Baseline', line=dict(color='rgba(120,120,120,0.6)')))

    fig.update_layout(
        title=title,
        xaxis=dict(autorange='reversed', title='ppm', showgrid=True, gridcolor='lightgray'),
        yaxis=dict(title='Intensity', showgrid=True, gridcolor='lightgray'),
        paper_bgcolor='white',
        plot_bgcolor='white'
    )
    plot(fig, auto_open=True)

# --------------------------------------------------------------------------
# 7) Reading TSV
# --------------------------------------------------------------------------

def read_csf_tsv(tsv_path: str) -> dict[str, tuple[float, float]]:
    df = pd.read_csv(tsv_path, sep='\t')
    # support legacy (min/max) and new (min_μM/max_μM) schema
    if {"hmdb_id", "min", "max"}.issubset(df.columns):
        min_col, max_col = "min", "max"
    elif {"hmdb_id", "min_μM", "max_μM"}.issubset(df.columns):
        min_col, max_col = "min_μM", "max_μM"
    else:
        raise ValueError("The TSV file must contain columns: hmdb_id + (min,max) or (min_μM,max_μM)")

    ranges: dict[str, tuple[float, float]] = {}
    for _, row in df.iterrows():
        hmdb_raw = str(row.get("hmdb_id", "")).strip()
        if not hmdb_raw:
            continue
        try:
            min_val = float(row.get(min_col, 0.0))
            max_val = float(row.get(max_col, 0.0))
        except (TypeError, ValueError):
            continue
        ids = [x.strip() for x in hmdb_raw.split(";") if x.strip()]
        for hmdb_id in ids:
            if hmdb_id in ranges:
                cur_min, cur_max = ranges[hmdb_id]
                ranges[hmdb_id] = (min(cur_min, min_val), max(cur_max, max_val))
            else:
                ranges[hmdb_id] = (min_val, max_val)
    return ranges


def read_csf_nh_anchor(tsv_path: str) -> dict[str, tuple[float | None, int | None, float | None]]:
    df = pd.read_csv(tsv_path, sep='\t')
    anchor_col = "anchor" if "anchor" in df.columns else None
    nh_col = "nH" if "nH" in df.columns else None
    shift_col = "shift_ppm" if "shift_ppm" in df.columns else None
    if anchor_col is None and nh_col is None and shift_col is None:
        return {}
    out: dict[str, tuple[float | None, int | None, float | None]] = {}
    for _, row in df.iterrows():
        hid = str(row.get("hmdb_id", "")).strip()
        if not hid:
            continue
        anchor = None
        nh_val = None
        shift_val = None
        if anchor_col:
            try:
                anchor = float(row.get(anchor_col))
            except (TypeError, ValueError):
                anchor = None
        if nh_col:
            try:
                nh_val = int(float(row.get(nh_col)))
            except (TypeError, ValueError):
                nh_val = None
        if shift_col:
            try:
                shift_candidate = float(row.get(shift_col))
                shift_val = shift_candidate if np.isfinite(shift_candidate) else None
            except (TypeError, ValueError):
                shift_val = None
        out[hid] = (anchor, nh_val, shift_val)
    return out


def read_signal_manual_positions(tsv_path: str | None) -> dict[tuple[str, int], float]:
    if not tsv_path:
        return {}
    path = Path(tsv_path)
    if not path.is_file():
        return {}
    df = pd.read_csv(path, sep="\t")
    required = {"hmdb_id", "signal_index", "manual_center_ppm"}
    if not required.issubset(df.columns):
        raise ValueError(
            "Signal manual shift TSV must contain columns: hmdb_id, signal_index, manual_center_ppm"
        )
    out: dict[tuple[str, int], float] = {}
    for _, row in df.iterrows():
        hmdb_id = str(row.get("hmdb_id", "")).strip().upper()
        if not hmdb_id:
            continue
        try:
            sig_idx = int(row.get("signal_index"))
        except (TypeError, ValueError):
            continue
        raw_target = row.get("manual_center_ppm")
        if raw_target is None or (isinstance(raw_target, float) and np.isnan(raw_target)):
            continue
        raw_text = str(raw_target).strip()
        if raw_text == "":
            continue
        try:
            target_ppm = float(raw_target)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(target_ppm):
            continue
        out[(hmdb_id, sig_idx)] = target_ppm
    return out


def read_signal_manual_positions_many(tsv_paths: list[str | None]) -> dict[tuple[str, int], float]:
    merged: dict[tuple[str, int], float] = {}
    for tsv_path in tsv_paths:
        current = read_signal_manual_positions(tsv_path)
        if current:
            merged.update(current)
    return merged


def read_simple_panel_tsv(tsv_path: str | None) -> list[dict]:
    if not tsv_path:
        return []
    path = Path(tsv_path)
    if not path.is_file():
        return []
    df = pd.read_csv(path, sep="\t")
    required = {"hmdb_id", "name"}
    if not required.issubset(df.columns):
        raise ValueError("Panel TSV must contain columns: hmdb_id, name")
    rows: list[dict] = []
    for _, row in df.iterrows():
        hmdb_id = str(row.get("hmdb_id", "")).strip().upper()
        name = str(row.get("name", "")).strip()
        if not hmdb_id or not name:
            continue
        parsed = {
            "hmdb_id": hmdb_id,
            "name": name,
            "anchor": str(row.get("anchor", "")).strip(),
            "shift_ppm": str(row.get("shift_ppm", "")).strip(),
            "presence_prob": str(row.get("presence_prob", "")).strip(),
            "anchor_height_min": str(row.get("anchor_height_min", "")).strip(),
            "anchor_height_max": str(row.get("anchor_height_max", "")).strip(),
        }
        rows.append(parsed)
    return rows


def validate_panel_uniqueness(panel_rows_map: dict[str, list[dict]]) -> None:
    seen: dict[str, str] = {}
    duplicates: list[tuple[str, str, str]] = []
    for panel_name, rows in panel_rows_map.items():
        for row in rows:
            hmdb_id = str(row.get("hmdb_id", "")).strip().upper()
            if not hmdb_id or hmdb_id == "TSP-D4":
                continue
            previous = seen.get(hmdb_id)
            if previous and previous != panel_name:
                duplicates.append((hmdb_id, previous, panel_name))
            else:
                seen[hmdb_id] = panel_name
    if duplicates:
        text = ", ".join(f"{hmdb_id} ({left}, {right})" for hmdb_id, left, right in duplicates)
        raise ValueError(f"Duplicate HMDB IDs across panel files are not allowed: {text}")


def _safe_float_or_none(value) -> float | None:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val):
        return None
    return float(val)


def _max_peak_anchor_for_metabolite(metabolite_obj: dict) -> float | None:
    best_score = None
    best_ppm = None
    for sig in metabolite_obj.get("signals", []) or []:
        positions = sig.get("positions") or []
        heights = sig.get("heights") or []
        if not positions or not heights or len(positions) != len(heights):
            continue
        base_intensity = _safe_float_or_none(sig.get("intensity"))
        if base_intensity is None:
            base_intensity = 1.0
        for pos, height in zip(positions, heights):
            pos_f = _safe_float_or_none(pos)
            height_f = _safe_float_or_none(height)
            if pos_f is None or height_f is None:
                continue
            score = float(base_intensity) * float(height_f)
            if best_score is None or score > best_score:
                best_score = score
                best_ppm = float(pos_f)
    return best_ppm


def _sample_anchor_height(panel_row: dict, rng: np.random.Generator) -> float | None:
    h_min = _safe_float_or_none(panel_row.get("anchor_height_min"))
    h_max = _safe_float_or_none(panel_row.get("anchor_height_max"))
    if h_min is None or h_max is None:
        return None
    if h_min <= 0 or h_max <= 0:
        return None
    low = min(h_min, h_max)
    high = max(h_min, h_max)
    if abs(high - low) < 1e-15:
        sampled = low
    else:
        sampled = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    return max(sampled, 0.0)


def build_metadata_from_noncore_panels(
    panel_rows_map: dict[str, list[dict]],
    spinbase_lookup: dict[str, dict],
    panel_presence_probs: dict[str, float],
    rng: np.random.Generator,
) -> tuple[list[dict], dict[str, str], dict[str, tuple[float | None, int | None, float | None]], dict[str, dict]]:
    metadata: list[dict] = []
    panel_assignment: dict[str, str] = {}
    anchor_overrides: dict[str, tuple[float | None, int | None, float | None]] = {}
    sampled_info: dict[str, dict] = {}
    for panel_name in ("high", "medium", "optional"):
        default_presence_prob = float(panel_presence_probs.get(panel_name, 0.0))
        default_presence_prob = float(np.clip(default_presence_prob, 0.0, 1.0))
        for row in panel_rows_map.get(panel_name, []):
            hmdb_id = str(row.get("hmdb_id", "")).strip().upper()
            if not hmdb_id:
                continue
            presence_prob = _safe_float_or_none(row.get("presence_prob"))
            if presence_prob is None:
                presence_prob = default_presence_prob
            presence_prob = float(np.clip(presence_prob, 0.0, 1.0))
            if rng.random() >= presence_prob:
                continue
            metabolite_obj = spinbase_lookup.get(hmdb_id)
            if not metabolite_obj:
                continue
            anchor_ppm = _max_peak_anchor_for_metabolite(metabolite_obj)
            if anchor_ppm is None:
                continue
            sampled_anchor_height = _sample_anchor_height(row, rng)
            if sampled_anchor_height is None or sampled_anchor_height <= 0:
                continue
            tmp_obj = dict(metabolite_obj)
            tmp_obj["anchor"] = float(anchor_ppm)
            scale = _anchor_scale_for_metabolite(tmp_obj)
            concentration = sampled_anchor_height / scale if scale and scale > 0 else 0.0
            if concentration <= 0:
                continue
            metadata.append({(hmdb_id, float(concentration)): metabolite_obj.get("signals", "")})
            panel_assignment[hmdb_id] = panel_name
            shift_val = _safe_float_or_none(row.get("shift_ppm"))
            anchor_overrides[hmdb_id] = (float(anchor_ppm), None, shift_val if shift_val is not None else 0.0)
            sampled_info[hmdb_id] = {
                "panel": panel_name,
                "presence_prob": float(presence_prob),
                "anchor_ppm_auto": float(anchor_ppm),
                "anchor_height_sampled": float(sampled_anchor_height),
            }
    return metadata, panel_assignment, anchor_overrides, sampled_info


def read_manual_concentration_scales(tsv_path: str | None) -> dict[str, dict]:
    if not tsv_path:
        return {"metabolite_scales": {}, "signal_scales": {}}
    path = Path(tsv_path)
    if not path.is_file():
        return {"metabolite_scales": {}, "signal_scales": {}}
    df = pd.read_csv(path, sep="\t")
    required = {"hmdb_id", "scale_percent"}
    if not required.issubset(df.columns):
        raise ValueError(
            "Manual concentration scale TSV must contain columns: hmdb_id, scale_percent"
        )
    metabolite_scales: dict[str, float] = {}
    signal_scales: dict[tuple[str, int], float] = {}
    for _, row in df.iterrows():
        hmdb_id = str(row.get("hmdb_id", "")).strip().upper()
        if not hmdb_id:
            continue
        raw_percent = row.get("scale_percent", 100.0)
        if raw_percent is None or (isinstance(raw_percent, float) and np.isnan(raw_percent)):
            scale_factor = 1.0
        else:
            raw_text = str(raw_percent).strip()
            if raw_text == "":
                scale_factor = 1.0
            else:
                try:
                    scale_factor = float(raw_percent) / 100.0
                except (TypeError, ValueError):
                    continue
        if not np.isfinite(scale_factor):
            continue
        scale_factor = max(0.0, scale_factor)
        raw_sig_idx = row.get("signal_index", None) if "signal_index" in df.columns else None
        if raw_sig_idx is None or (isinstance(raw_sig_idx, float) and np.isnan(raw_sig_idx)):
            metabolite_scales[hmdb_id] = scale_factor
            continue
        raw_sig_text = str(raw_sig_idx).strip()
        if raw_sig_text == "":
            metabolite_scales[hmdb_id] = scale_factor
            continue
        try:
            sig_idx = int(raw_sig_idx)
        except (TypeError, ValueError):
            continue
        signal_scales[(hmdb_id, sig_idx)] = scale_factor
    return {
        "metabolite_scales": metabolite_scales,
        "signal_scales": signal_scales,
    }


def apply_manual_concentration_scales(
    metadata: list,
    manual_scales: dict[str, dict] | None = None,
) -> tuple[list, dict[str, dict[str, float]]]:
    if not manual_scales:
        return metadata, {}
    metabolite_scale_map = manual_scales.get("metabolite_scales", {}) if isinstance(manual_scales, dict) else {}
    scaled_metadata = []
    applied: dict[str, dict[str, float]] = {}
    for entry in metadata:
        parsed = _parse_metabolite_entry(entry)
        if not parsed:
            scaled_metadata.append(entry)
            continue
        hmdb_id, conc, signals = parsed
        hmdb_key = str(hmdb_id).strip().upper()
        scale_factor = float(metabolite_scale_map.get(hmdb_key, 1.0))
        scaled_conc = float(conc) * scale_factor
        scaled_metadata.append({(hmdb_id, float(scaled_conc)): signals})
        if abs(scale_factor - 1.0) > 1e-12:
            applied[hmdb_key] = {
                "scale_factor": float(scale_factor),
                "scale_percent": float(scale_factor * 100.0),
                "original_concentration": float(conc),
                "scaled_concentration": float(scaled_conc),
            }
    return scaled_metadata, applied


def read_constraints_yaml(path_str: str | None) -> list[dict]:
    if not path_str:
        return []
    path = Path(path_str)
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rules = data.get("rules", [])
    if not isinstance(rules, list):
        raise ValueError("Constraints YAML must contain a top-level 'rules' list.")
    parsed: list[dict] = []
    for idx, rule in enumerate(rules):
        if not isinstance(rule, dict):
            continue
        if rule.get("enabled", True) is False:
            continue
        if str(rule.get("type", "")).strip() != "signal_relation":
            continue
        left = rule.get("left") or {}
        right = rule.get("right") or {}
        left_hmdb = str(left.get("hmdb_id", "")).strip().upper()
        right_hmdb = str(right.get("hmdb_id", "")).strip().upper()
        if not left_hmdb or not right_hmdb:
            continue
        try:
            left_signal_index = int(left.get("signal_index"))
            right_signal_index = int(right.get("signal_index"))
        except (TypeError, ValueError):
            continue
        relation = str(rule.get("relation", "<=")).strip()
        if relation not in {"<=", ">="}:
            continue
        adjust = str(rule.get("adjust", "left")).strip().lower()
        if adjust not in {"left", "right"}:
            adjust = "left"
        metric = str(rule.get("metric", "peak_proxy")).strip().lower()
        if metric != "peak_proxy":
            continue
        margin = _safe_float_or_none(rule.get("margin_factor", 1.0))
        if margin is None or margin <= 0:
            margin = 1.0
        parsed.append({
            "id": str(rule.get("id", f"constraint_{idx}")).strip() or f"constraint_{idx}",
            "type": "signal_relation",
            "left_hmdb_id": left_hmdb,
            "left_signal_index": left_signal_index,
            "right_hmdb_id": right_hmdb,
            "right_signal_index": right_signal_index,
            "relation": relation,
            "adjust": adjust,
            "metric": metric,
            "margin_factor": float(margin),
        })
    return parsed


def _lookup_spinbase_entity(spinbase: dict, hmdb_or_alias: str) -> dict | None:
    key = str(hmdb_or_alias).strip().upper()
    for metabolite in spinbase.get("metabolites", []) or []:
        if str(metabolite.get("hmdb_id", "")).strip().upper() == key:
            return metabolite
    for std in spinbase.get("standards", []) or []:
        if str(std.get("alias", "")).strip().upper() == key:
            return std
    return None


def _signal_peak_proxy_scale(
    entity_obj: dict | None,
    signal_index: int,
    signal_scales: dict[tuple[str, int], float] | None,
    hmdb_or_alias: str,
) -> float | None:
    if not entity_obj:
        return None
    signals = entity_obj.get("signals", []) or []
    if signal_index < 0 or signal_index >= len(signals):
        return None
    sig = signals[signal_index]
    heights = sig.get("heights") or []
    try:
        peak_height = float(max(heights)) if heights else 1.0
    except Exception:
        peak_height = 1.0
    base_intensity = _safe_float_or_none(sig.get("intensity"))
    if base_intensity is None:
        base_intensity = 1.0
    signal_scale = 1.0
    if signal_scales:
        signal_scale = float(signal_scales.get((str(hmdb_or_alias).strip().upper(), int(signal_index)), 1.0))
    signal_scale = max(0.0, signal_scale)
    return float(base_intensity) * float(peak_height) * float(signal_scale)


def apply_constraints(
    metadata: list,
    spinbase: dict,
    constraints: list[dict] | None,
    signal_scales: dict[tuple[str, int], float] | None = None,
) -> tuple[list, list[dict]]:
    if not constraints:
        return metadata, []
    concentration_map: dict[str, float] = {}
    signal_map: dict[str, object] = {}
    ordered_ids: list[str] = []
    for entry in metadata:
        parsed = _parse_metabolite_entry(entry)
        if not parsed:
            continue
        hmdb_id, conc, signals = parsed
        hmdb_key = str(hmdb_id).strip().upper()
        concentration_map[hmdb_key] = float(conc)
        signal_map[hmdb_key] = signals
        if hmdb_key not in ordered_ids:
            ordered_ids.append(hmdb_key)

    applied: list[dict] = []
    for rule in constraints:
        left_id = rule["left_hmdb_id"]
        right_id = rule["right_hmdb_id"]
        if left_id not in concentration_map or right_id not in concentration_map:
            continue
        left_obj = _lookup_spinbase_entity(spinbase, left_id)
        right_obj = _lookup_spinbase_entity(spinbase, right_id)
        left_scale = _signal_peak_proxy_scale(left_obj, int(rule["left_signal_index"]), signal_scales, left_id)
        right_scale = _signal_peak_proxy_scale(right_obj, int(rule["right_signal_index"]), signal_scales, right_id)
        if left_scale is None or right_scale is None or left_scale <= 0 or right_scale <= 0:
            continue
        left_proxy = float(concentration_map[left_id]) * float(left_scale)
        right_proxy = float(concentration_map[right_id]) * float(right_scale)
        relation = str(rule["relation"])
        margin = float(rule.get("margin_factor", 1.0))
        violated = left_proxy > right_proxy * margin if relation == "<=" else left_proxy < right_proxy * margin
        if not violated:
            continue
        adjust = str(rule.get("adjust", "left"))
        if relation == "<=":
            if adjust == "left":
                new_conc = (right_proxy * margin) / left_scale
                adjusted_id = left_id
            else:
                new_conc = left_proxy / (right_scale * max(margin, 1e-12))
                adjusted_id = right_id
        else:
            if adjust == "left":
                new_conc = (right_proxy * margin) / left_scale
                adjusted_id = left_id
            else:
                new_conc = left_proxy / (right_scale * max(margin, 1e-12))
                adjusted_id = right_id
        old_conc = float(concentration_map[adjusted_id])
        new_conc = max(0.0, float(new_conc))
        concentration_map[adjusted_id] = new_conc
        applied.append({
            "id": rule["id"],
            "type": rule["type"],
            "relation": relation,
            "adjusted_hmdb_id": adjusted_id,
            "left_hmdb_id": left_id,
            "left_signal_index": int(rule["left_signal_index"]),
            "right_hmdb_id": right_id,
            "right_signal_index": int(rule["right_signal_index"]),
            "left_proxy_before": float(left_proxy),
            "right_proxy_before": float(right_proxy),
            "old_concentration": float(old_conc),
            "new_concentration": float(new_conc),
        })

    rebuilt = []
    for hmdb_id in ordered_ids:
        rebuilt.append({(hmdb_id, float(concentration_map[hmdb_id])): signal_map[hmdb_id]})
    return rebuilt, applied


def read_artifact_candidate_ranges(
    tsv_path: str,
    spinbase: dict,
    exclude_hmdb_ids: set[str] | None = None,
    allowed_biospecimens: list[str] | None = None,
    adult_only: bool = True,
) -> dict[str, list[dict]]:
    df = pd.read_csv(tsv_path, sep="\t")
    required = {
        "hmdb_id",
        "name",
        "biospecimen",
        "concentration_min_µM",
        "concentration_max_µM",
        "subject_age",
    }
    if not required.issubset(df.columns):
        raise ValueError(
            "Artifact concentration TSV must contain: "
            "hmdb_id, name, biospecimen, concentration_min_µM, concentration_max_µM, subject_age"
        )

    exclude = {str(x).strip().upper() for x in (exclude_hmdb_ids or set()) if str(x).strip()}
    allowed = {str(x).strip() for x in (allowed_biospecimens or []) if str(x).strip()}
    metabolite_map = {
        str(m.get("hmdb_id", "")).strip().upper(): m
        for m in spinbase.get("metabolites", [])
        if str(m.get("hmdb_id", "")).strip()
    }
    grouped: dict[tuple[str, str], dict] = {}

    for _, row in df.iterrows():
        hmdb_id = str(row.get("hmdb_id", "")).strip().upper()
        if not hmdb_id or hmdb_id in exclude:
            continue
        metabolite_obj = metabolite_map.get(hmdb_id)
        if not metabolite_obj:
            continue
        biospecimen = str(row.get("biospecimen", "")).strip()
        if allowed and biospecimen not in allowed:
            continue
        if adult_only and str(row.get("subject_age", "")).strip() != "Adult (>18 years old)":
            continue
        try:
            min_val = float(row.get("concentration_min_µM"))
            max_val = float(row.get("concentration_max_µM"))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(min_val) or not np.isfinite(max_val):
            continue
        key = (biospecimen, hmdb_id)
        if key not in grouped:
            grouped[key] = {
                "hmdb_id": hmdb_id,
                "name": str(row.get("name", "")).strip(),
                "biospecimen": biospecimen,
                "min_uM": min_val,
                "max_uM": max_val,
            }
        else:
            grouped[key]["min_uM"] = min(grouped[key]["min_uM"], min_val)
            grouped[key]["max_uM"] = max(grouped[key]["max_uM"], max_val)

    out: dict[str, list[dict]] = {}
    for candidate in grouped.values():
        max_uM = float(candidate["max_uM"])
        if max_uM <= 0:
            continue
        biospecimen = str(candidate["biospecimen"])
        out.setdefault(biospecimen, []).append(candidate)
    for biospecimen in out:
        out[biospecimen].sort(key=lambda item: (item["name"].lower(), item["hmdb_id"]))
    return out


def choose_artifact_effective_concentration(
    existing_metadata: list,
    normalized_rank: float,
    scale_range: tuple[float, float],
    rng: np.random.Generator,
) -> float:
    concentrations: list[float] = []
    for entry in existing_metadata:
        parsed = _parse_metabolite_entry(entry)
        if not parsed:
            continue
        _, conc, _ = parsed
        try:
            conc_f = float(conc)
        except (TypeError, ValueError):
            continue
        if np.isfinite(conc_f) and conc_f > 0:
            concentrations.append(conc_f)

    if not concentrations:
        return 0.0

    concentrations_arr = np.asarray(concentrations, dtype=float)
    quantile = float(np.clip(0.2 + 0.6 * normalized_rank, 0.0, 1.0))
    base_value = float(np.quantile(concentrations_arr, quantile))
    scale_low = max(0.0, float(scale_range[0]))
    scale_high = max(scale_low, float(scale_range[1]))
    scale_multiplier = float(rng.uniform(scale_low, scale_high))
    return base_value * scale_multiplier

# --------------------------------------------------------------------------
# 8) Generating random set
# --------------------------------------------------------------------------

import numpy as np
import pandas as pd

def generate_random_metabolite_set(ranges: dict[str, tuple[float, float]], spinbase: dict) -> list[dict]:
    metabolites = spinbase.get("metabolites", [])
    metabolite_map = {met_obj.get("hmdb_id", "").lower(): met_obj for met_obj in metabolites}
    # Reference standards (e.g. TSP-d4) may be listed in a panel, but SpinBase keeps
    # them under "standards"; the standard path adds them, so they are not sampled here.
    standard_aliases = {str(std.get("alias", "")).lower() for std in spinbase.get("standards", [])}

    metadata = []
    for hmdb_id, (min_val, max_val) in ranges.items():
        hmdb_key = hmdb_id.lower()
        if hmdb_key not in metabolite_map:
            if hmdb_key in standard_aliases:
                continue
            raise ValueError(f"Panel ID missing from SpinBase: {hmdb_id}")
        min_val = max(0.0, min_val)
        if max_val < min_val:
            max_val = min_val
        if max_val == 0:
            max_val = 0.01
        concentration = np.random.uniform(min_val, max_val)
        metadata.append({(hmdb_id, concentration): metabolite_map[hmdb_key].get("signals", [])})

    return metadata


def read_profiles_tsv(tsv_path: str) -> list[dict[str, float]]:
    df = pd.read_csv(tsv_path, sep="\t")
    if df.empty:
        return []
    col_map: dict[str, str] = {}
    for col in df.columns:
        if col == "sample_id":
            continue
        hmdb_id = str(col).split("|")[0].strip()
        if hmdb_id:
            col_map[col] = hmdb_id
    profiles: list[dict[str, float]] = []
    for _, row in df.iterrows():
        sample: dict[str, float] = {}
        for col, hmdb_id in col_map.items():
            try:
                val = float(row[col])
            except (TypeError, ValueError):
                continue
            if np.isnan(val):
                continue
            sample[hmdb_id] = val
        profiles.append(sample)
    return profiles


def _anchor_scale_for_metabolite(metabolite_obj: dict) -> float:
    anchor = metabolite_obj.get("anchor")
    try:
        anchor = float(anchor) if anchor is not None else None
    except (TypeError, ValueError):
        anchor = None

    best_sig = None
    if anchor is not None:
        best_delta = None
        for sig in metabolite_obj.get("signals", []):
            center = sig.get("center")
            if center is None:
                positions = sig.get("positions") or []
                if positions:
                    try:
                        center = float(sum(positions)) / len(positions)
                    except Exception:
                        center = None
            try:
                delta = abs(float(center) - anchor) if center is not None else None
            except (TypeError, ValueError):
                delta = None
            if delta is None:
                continue
            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_sig = sig

    if best_sig is None:
        return metabolite_max_peak_scale(metabolite_obj)

    positions = best_sig.get("positions") or []
    heights = best_sig.get("heights") or []
    base_intensity = float(best_sig.get("intensity", 1.0))
    peak_height = None
    if positions and heights and len(positions) == len(heights) and anchor is not None:
        try:
            idx = min(range(len(positions)), key=lambda i: abs(float(positions[i]) - anchor))
            peak_height = float(heights[idx])
        except Exception:
            peak_height = None
    if peak_height is None and heights:
        try:
            peak_height = float(max(heights))
        except Exception:
            peak_height = None
    if peak_height is None or peak_height <= 0:
        return metabolite_max_peak_scale(metabolite_obj)
    return base_intensity * peak_height


def build_metadata_from_profile(
    profile: dict[str, float],
    spinbase: dict,
    value_mode: str = "height",
) -> list[tuple[str, float]]:
    metabolites = spinbase.get("metabolites", [])
    metabolite_map = {met_obj.get("hmdb_id", "").lower(): met_obj for met_obj in metabolites}
    metadata = []
    value_mode = str(value_mode).strip().lower()
    for hmdb_id, value in profile.items():
        hmdb_key = hmdb_id.lower()
        if hmdb_key not in metabolite_map:
            continue
        try:
            raw_val = float(value)
        except (TypeError, ValueError):
            continue
        if value_mode == "anchor_height":
            if raw_val <= 0:
                concentration = 0.0
            else:
                metabolite_obj = metabolite_map[hmdb_key]
                scale = _anchor_scale_for_metabolite(metabolite_obj)
                concentration = raw_val / scale if scale > 0 else 0.0
        else:
            concentration = raw_val
        metadata.append({(hmdb_id, float(concentration)): metabolite_map[hmdb_key].get("signals", "")})
    return metadata


# --------------------------------------------------------------------------
# 9) store_spectrum_in_sqlite
# --------------------------------------------------------------------------

def store_spectrum_in_sqlite(db_path: str,
                             spectrum_id: int,
                             ppm_file_path: str,
                             intensity_file_path: str,
                             metadata: dict):
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS spectra (
        id INTEGER PRIMARY KEY,
        ppm_path TEXT,
        intensity_path TEXT,
        metadata TEXT
    )
    """)

    metadata_json = json.dumps(metadata)
    cur.execute("""
    INSERT OR REPLACE INTO spectra (id, ppm_path, intensity_path, metadata)
    VALUES (?, ?, ?, ?)
    """, (spectrum_id, ppm_file_path, intensity_file_path, metadata_json))
    con.commit()
    con.close()

# --------------------------------------------------------------------------
# 10) store_spectrum_in_hdf5
# --------------------------------------------------------------------------

def store_spectrum_in_hdf5(hdf5_path: str,
                           spectrum_id: int,
                           ppm_axis: np.ndarray,
                           intensity: np.ndarray,
                           metadata: dict,
                           water: np.ndarray | None = None,
                           metabolite_profiles: dict[str, np.ndarray] | None = None):
    with h5py.File(hdf5_path, 'a') as h5f:
        group_name = spectrum_group_name(spectrum_id)
        if group_name in h5f:
            del h5f[group_name]
        grp = h5f.create_group(group_name)
        grp.create_dataset("ppm", data=ppm_axis, compression="gzip")
        grp.create_dataset("intensity", data=intensity, compression="gzip")
        if water is not None:
            grp.create_dataset("water", data=water, compression="gzip")
        if metabolite_profiles:
            prof_grp = grp.create_group("metabolite_profiles")
            for hmdb_id, prof in metabolite_profiles.items():
                if prof is None:
                    continue
                key = str(hmdb_id)
                prof_grp.create_dataset(key, data=prof, compression="gzip")
        grp.attrs["metadata"] = json.dumps(metadata)


def write_dataset_metadata_json(hdf5_path: str, metadata: dict) -> None:
    hdf5_path = Path(hdf5_path)
    meta_path = hdf5_path.with_suffix(hdf5_path.suffix + ".metadata.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

# --------------------------------------------------------------------------
# 11) scale_spectrum_by_reference
# --------------------------------------------------------------------------

def scale_spectrum_by_reference(spinbase_json_path,
                                ppm_array,
                                intensity_array,
                                reference_alias="TSP-d4",
                                window=0.2,
                                target_ppm=0.0,
                                target_amp=1.0):
    """
    Finds the maximum peak within +/- 'window' ppm around the reference alias
    (like TSP-d4 or DSS) and scales the entire spectrum so that this peak amplitude = 1.0.
    """
    ppm_array = np.array(ppm_array)
    intensity_array = np.array(intensity_array)

    spinbase_data = read_spinbase(spinbase_json_path)
    standards = spinbase_data.get("standards", [])

    reference_ppm = None
    for std_obj in standards:
        if std_obj.get("alias", "").lower() == reference_alias.lower():
            sigs = std_obj.get("signals", [])
            if sigs and "center" in sigs[0]:
                reference_ppm = sigs[0]["center"]
            break

    if reference_ppm is None:
        print(f"[WARN] Reference alias '{reference_alias}' not found in spinbase. No scaling applied.")
        return ppm_array, intensity_array, 0.0, 1.0

    low_bound = reference_ppm - window
    high_bound = reference_ppm + window
    mask = (ppm_array >= low_bound) & (ppm_array <= high_bound)
    sub_int = intensity_array[mask]
    if len(sub_int) < 1:
        return ppm_array, intensity_array, 0.0, 1.0

    peak_height = np.max(sub_int)
    if peak_height <= 0:
        return ppm_array, intensity_array, 0.0, 1.0

    peak_ppm = ppm_array[mask][np.argmax(sub_int)]
    shift_delta = peak_ppm - target_ppm
    shifted_ppm = ppm_array - shift_delta
    scale_factor = target_amp / peak_height
    scaled_int = intensity_array * scale_factor
    return shifted_ppm, scaled_int, shift_delta, scale_factor


def scale_spectrum_by_reference_integral(spinbase_json_path,
                                         ppm_array,
                                         intensity_array,
                                         reference_alias="TSP-d4",
                                         window=0.2,
                                         target_ppm=0.0,
                                         target_concentration: float | None = None,
                                         target_integral: float | None = None):
    """
    Scales the spectrum so that the integral around the reference peak matches
    target_integral OR (target_concentration * nH of reference).
    """
    ppm_array = np.array(ppm_array)
    intensity_array = np.array(intensity_array)

    spinbase_data = read_spinbase(spinbase_json_path)
    standards = spinbase_data.get("standards", [])

    reference_ppm = None
    reference_nh = None
    for std_obj in standards:
        if std_obj.get("alias", "").lower() == reference_alias.lower():
            sigs = std_obj.get("signals", [])
            if sigs:
                reference_ppm = sigs[0].get("center")
                reference_nh = sigs[0].get("nH")
            break

    if reference_ppm is None:
        print(f"[WARN] Reference alias '{reference_alias}' not found in spinbase. No scaling applied.")
        return ppm_array, intensity_array, 0.0, 1.0

    low_bound = reference_ppm - window
    high_bound = reference_ppm + window
    mask = (ppm_array >= low_bound) & (ppm_array <= high_bound)
    sub_int = intensity_array[mask]
    if len(sub_int) < 1:
        return ppm_array, intensity_array, 0.0, 1.0

    peak_ppm = ppm_array[mask][np.argmax(sub_int)]
    shift_delta = peak_ppm - target_ppm
    shifted_ppm = ppm_array - shift_delta

    cur_integral = float(np.trapz(sub_int, ppm_array[mask]))
    if abs(cur_integral) < 1e-12:
        return shifted_ppm, intensity_array, shift_delta, 1.0

    if target_integral is None:
        if target_concentration is None:
            return shifted_ppm, intensity_array, shift_delta, 1.0
        try:
            nh_val = float(reference_nh) if reference_nh is not None else None
        except (TypeError, ValueError):
            nh_val = None
        if nh_val is None:
            return shifted_ppm, intensity_array, shift_delta, 1.0
        target_integral = float(target_concentration) * nh_val

    scale_factor = target_integral / cur_integral
    scaled_int = intensity_array * scale_factor
    return shifted_ppm, scaled_int, shift_delta, scale_factor

# --------------------------------------------------------------------------
# 11.5) slice_spectrum_ppm
# --------------------------------------------------------------------------

def slice_spectrum_ppm(ppm_axis, intensity, ppm_min=None, ppm_max=None):
    if ppm_min is None and ppm_max is None:
        return ppm_axis, intensity
    if ppm_min is None:
        ppm_min = np.min(ppm_axis)
    if ppm_max is None:
        ppm_max = np.max(ppm_axis)
    low = min(ppm_min, ppm_max)
    high = max(ppm_min, ppm_max)
    mask = (ppm_axis >= low) & (ppm_axis <= high)
    return ppm_axis[mask], intensity[mask]


def _parse_metabolite_entry(entry):
    if isinstance(entry, dict):
        if not entry:
            return None
        key = next(iter(entry.keys()))
        if isinstance(key, tuple) and len(key) == 2:
            hmdb_id, conc = key
        else:
            return None
        signals = list(entry.values())
        try:
            conc = float(conc)
        except (TypeError, ValueError):
            return None
        return str(hmdb_id), conc, signals
    if isinstance(entry, (tuple, list)) and len(entry) == 2:
        hmdb_id, conc = entry
        try:
            conc = float(conc)
        except (TypeError, ValueError):
            return None
        return str(hmdb_id), conc, []
    return None


def _signal_positions_from_metadata(signals_obj):
    positions = []
    if isinstance(signals_obj, dict):
        signals = [signals_obj]
    elif isinstance(signals_obj, list):
        signals = signals_obj
    else:
        return positions

    for sig in signals:
        if not isinstance(sig, dict):
            continue
        if "positions" in sig and isinstance(sig["positions"], list):
            positions.extend(sig["positions"])
        elif "center" in sig:
            positions.append(sig["center"])
        elif "ppm" in sig:
            positions.append(sig["ppm"])
    return [p for p in positions if isinstance(p, (int, float))]


def _anchor_from_shifted_signals(signals: list[dict], default_anchor: float | None) -> float | None:
    if not signals:
        return default_anchor
    if default_anchor is None:
        return default_anchor
    try:
        default_anchor = float(default_anchor)
    except (TypeError, ValueError):
        return default_anchor
    best_pos = None
    best_delta = None
    for sig in signals:
        positions = sig.get("positions") or []
        for pos in positions:
            try:
                pos_f = float(pos)
            except (TypeError, ValueError):
                continue
            delta = abs(pos_f - default_anchor)
            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_pos = pos_f
    if best_pos is None:
        return default_anchor
    return best_pos


def _signal_reference_ppm(sig: dict) -> float | None:
    positions = sig.get("positions") or []
    cleaned_positions = []
    for pos in positions:
        try:
            cleaned_positions.append(float(pos))
        except (TypeError, ValueError):
            continue
    if len(cleaned_positions) == 1:
        return cleaned_positions[0]
    center = sig.get("center")
    try:
        if center is not None:
            return float(center)
    except (TypeError, ValueError):
        pass
    if cleaned_positions:
        return float(sum(cleaned_positions)) / float(len(cleaned_positions))
    return None


def _apply_reference_shift_to_signals(signals: list[dict], ref_shift: float) -> list[dict]:
    if not signals or not ref_shift:
        return signals
    shifted = []
    for sig in signals:
        new_sig = dict(sig)
        if "positions" in sig and isinstance(sig["positions"], list):
            new_sig["positions"] = [float(p) - ref_shift for p in sig["positions"] if isinstance(p, (int, float))]
        if "center" in sig and isinstance(sig["center"], (int, float)):
            new_sig["center"] = float(sig["center"]) - ref_shift
        shifted.append(new_sig)
    return shifted


def filter_metabolites_by_ppm(metabolites_used, ref_shift, ppm_min, ppm_max):
    if ppm_min is None or ppm_max is None:
        return metabolites_used
    low = min(ppm_min, ppm_max)
    high = max(ppm_min, ppm_max)

    kept = []
    for entry in metabolites_used:
        signals_list = entry.get("signals", [])
        if not signals_list:
            kept.append(entry)
            continue
        positions = []
        for sig_obj in signals_list:
            positions.extend(_signal_positions_from_metadata(sig_obj))
        shifted_positions = [p - ref_shift for p in positions]
        if any(low <= p <= high for p in shifted_positions):
            kept.append(entry)
    return kept


def filter_signals_by_ppm(signals, ppm_min, ppm_max):
    if ppm_min is None or ppm_max is None:
        return signals
    low = min(ppm_min, ppm_max)
    high = max(ppm_min, ppm_max)
    kept = []
    for sig in signals or []:
        positions = _signal_positions_from_metadata(sig)
        if not positions:
            kept.append(sig)
            continue
        if any(low <= float(p) <= high for p in positions):
            kept.append(sig)
    return kept

# --------------------------------------------------------------------------
# 12) main()
# --------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--overwrite", action="store_true", help="Replace a completed output only after successful generation")
    args = parser.parse_args()

    config_path = args.config or str(Path(__file__).resolve().parent / "config.yaml")
    config = read_config(config_path)
    # Captured before generation: the manifest is assembled at the end, so taking
    # provenance there would record whatever the repository looked like by then
    # rather than the code and inputs the run actually used.
    provenance = run_provenance(config, {"config_file": config_path})

    seed_val = config.get("seed_rng", None)
    if seed_val is None:
        seed_val = int(np.random.SeedSequence().generate_state(1)[0])
    np.random.seed(seed_val)
    rng = np.random.default_rng(seed_val)

    spinbase_json_path = config["spinbase_json_path"]
    artifact_spinbase_json_path = str(config.get("artifact_spinbase_json_path", "data/spinbase/spinbase_1h.json"))
    spinbase_primary = read_spinbase(spinbase_json_path)
    spinbase_artifact = None
    if artifact_spinbase_json_path:
        artifact_spinbase_path = Path(artifact_spinbase_json_path)
        if not artifact_spinbase_path.is_absolute():
            artifact_spinbase_path = (ROOT.parent / artifact_spinbase_path).resolve()
        if artifact_spinbase_path.is_file():
            spinbase_artifact = read_spinbase(str(artifact_spinbase_path))
    spinbase_data = merge_spinbases(spinbase_primary, spinbase_artifact)
    name_lookup = {
        (m.get("hmdb_id") or "").strip().upper(): (m.get("name") or "").strip()
        for m in spinbase_data.get("metabolites", [])
    }

    tsv_path = config["metabolites_tsv_path"]
    csf_ranges = read_csf_tsv(tsv_path)
    csf_anchor_nh = read_csf_nh_anchor(tsv_path)
    signal_manual_positions = read_signal_manual_positions_many([
        config.get("signal_manual_positions_tsv_path", None),
        config.get("signal_manual_positions_high_tsv_path", None),
    ])
    manual_concentration_scales = read_manual_concentration_scales(
        config.get("manual_concentration_scales_tsv_path", None)
    )
    constraints_rules = read_constraints_yaml(
        config.get("constraints_yaml_path", None)
    )
    panel_mode = str(config.get("panel_mode", "legacy_csf_list")).strip().lower()
    if panel_mode not in {"legacy_csf_list", "multi_panel"}:
        raise ValueError(f"Unsupported panel_mode: {panel_mode}")
    core_panel_rows = read_simple_panel_tsv(config.get("panel_core_tsv_path", None))
    high_panel_rows = read_simple_panel_tsv(config.get("panel_high_tsv_path", None))
    medium_panel_rows = read_simple_panel_tsv(config.get("panel_medium_tsv_path", None))
    optional_panel_rows = read_simple_panel_tsv(config.get("panel_optional_tsv_path", None))
    if panel_mode == "multi_panel":
        validate_panel_uniqueness({
            "core": core_panel_rows,
            "high": high_panel_rows,
            "medium": medium_panel_rows,
            "optional": optional_panel_rows,
        })
    core_panel_hmdb_ids = {
        str(row.get("hmdb_id", "")).strip().upper()
        for row in core_panel_rows
        if str(row.get("hmdb_id", "")).strip()
    }
    noncore_panel_rows_map = {
        "high": high_panel_rows,
        "medium": medium_panel_rows,
        "optional": optional_panel_rows,
    }
    panel_presence_probs = {
        "core": float(config.get("panel_presence_prob_core", 1.0)),
        "high": float(config.get("panel_presence_prob_high", 0.5)),
        "medium": float(config.get("panel_presence_prob_medium", 0.2)),
        "optional": float(config.get("panel_presence_prob_optional", 0.03)),
    }
    core_ranges = (
        {hmdb_id: vals for hmdb_id, vals in csf_ranges.items() if hmdb_id.strip().upper() in core_panel_hmdb_ids}
        if panel_mode == "multi_panel" and core_panel_hmdb_ids
        else csf_ranges
    )

    num_spectra       = config["num_spectra"]
    output_format     = config["output_format"]
    freq_mhz          = config.get("freq_mhz", DEFAULT_FREQ_MHZ)
    ppm_min           = config["ppm_min"]
    ppm_max           = config["ppm_max"]
    n_points          = config["n_points"]
    full_ppm_min      = config.get("full_ppm_min", ppm_min)
    full_ppm_max      = config.get("full_ppm_max", ppm_max)
    full_n_points     = config.get("full_n_points", n_points)
    auto_adjust_n_points = bool(config.get("auto_adjust_n_points", False))
    ppm_step = None
    if auto_adjust_n_points:
        full_span = float(full_ppm_max) - float(full_ppm_min)
        if full_n_points and full_span != 0:
            ppm_step = full_span / (int(full_n_points) - 1)
            span = float(ppm_max) - float(ppm_min)
            n_points = int(round(span / ppm_step)) + 1
    gamma_range       = tuple(config["gamma_range"])
    sigma_range       = tuple(config["sigma_range"])
    # ranges: gamma and sigma drawn per signal from the ranges above. tsp_pairs: every line
    # of a spectrum gets one (gamma, sigma) measured on the TSP of an allowed experiment.
    line_shape_mode = str(config.get("line_shape_mode", "ranges")).strip().lower()
    if line_shape_mode not in {"ranges", "tsp_pairs"}:
        raise ValueError(f"Unsupported line_shape_mode: {line_shape_mode}")
    line_shape_pairs, line_shape_info = [], {}
    if line_shape_mode == "tsp_pairs":
        if not config.get("line_shape_pairs_path"):
            raise ValueError("line_shape_mode tsp_pairs needs line_shape_pairs_path.")
        line_shape_pairs, line_shape_info = load_line_shape_pairs(config["line_shape_pairs_path"])
    shift_random      = config["shift_random"]
    intra_signal_shift_range = tuple(config.get("intra_signal_shift_range", [0.0, 0.0]))
    noise_level       = config["noise_level"]
    noise_colored_strength = float(config.get("noise_colored_strength", 0.0))
    noise_colored_window = int(config.get("noise_colored_window", 31))
    parallel          = config["parallel"]
    concentration_mode = str(config.get("concentration_mode", "peak")).strip().lower()
    use_nh_amplitude = bool(config.get("use_nh_amplitude", False))
    standard_concentration = float(config.get("standard_concentration", DEFAULT_STD_CONC))
    standard_alias    = config.get("standard_alias", "TSP-d4")
    reference_target_ppm = config.get("reference_target_ppm", 0.0)
    reference_target_amp = config.get("reference_target_amp", 1.0)
    reference_window = config.get("reference_window", 0.2)
    reference_scale_mode = config.get("reference_scale_mode", "height")
    reference_target_concentration = config.get("reference_target_concentration", None)
    if reference_target_concentration is not None:
        reference_target_concentration = float(reference_target_concentration)
    reference_target_integral = config.get("reference_target_integral", None)
    if reference_target_integral is not None:
        reference_target_integral = float(reference_target_integral)
    partial_phase_chance   = config.get("partial_phase_chance", 0.5)
    max_phase_degs        = config.get("max_phase_degs", 30.0)
    signal_phase_chance = float(config.get("signal_phase_chance", 0.0))
    signal_phase0_range = tuple(config.get("signal_phase0_range", [0.0, 0.0]))
    signal_phase1_range = tuple(config.get("signal_phase1_range", [0.0, 0.0]))
    multiplet_artifact_spectrum_prob = float(config.get("multiplet_artifact_spectrum_prob", 0.0))
    multiplet_artifact_signal_prob = float(config.get("multiplet_artifact_signal_prob", 0.0))
    multiplet_phase0_range = tuple(config.get("multiplet_phase0_range", [0.0, 0.0]))
    multiplet_phase1_range = tuple(config.get("multiplet_phase1_range", [0.0, 0.0]))
    multiplet_subpeak_flip_prob = float(config.get("multiplet_subpeak_flip_prob", 0.0))
    multiplet_subpeak_flip_phase0_range = tuple(config.get("multiplet_subpeak_flip_phase0_range", [150.0, 210.0]))
    multiplet_subpeak_flip_mode = str(config.get("multiplet_subpeak_flip_mode", "inner_pair")).strip().lower()
    multiplet_flip_prob = float(config.get("multiplet_flip_prob", 0.0))
    multiplet_flip_phase0_range = tuple(config.get("multiplet_flip_phase0_range", [150.0, 210.0]))
    multiplet_subpeak_balance_sigma = float(config.get("multiplet_subpeak_balance_sigma", 0.0))
    multiplet_ripple_prob = float(config.get("multiplet_ripple_prob", 0.0))
    multiplet_ripple_amp_range = tuple(config.get("multiplet_ripple_amp_range", [0.0, 0.0]))
    multiplet_ripple_freq_range = tuple(config.get("multiplet_ripple_freq_range", [0.0, 0.0]))
    multiplet_ripple_width_range = tuple(config.get("multiplet_ripple_width_range", [0.0, 0.0]))
    multiplet_artifact_min_peaks = int(config.get("multiplet_artifact_min_peaks", 2))
    multiplet_artifact_name_whitelist = [
        str(x).strip().lower() for x in config.get("multiplet_artifact_name_whitelist", []) if str(x).strip()
    ]
    multiplet_artifact_hmdb_whitelist = [
        str(x).strip().upper() for x in config.get("multiplet_artifact_hmdb_whitelist", []) if str(x).strip()
    ]
    multiplet_artifact_signal_whitelist = [
        str(x).strip() for x in config.get("multiplet_artifact_signal_whitelist", []) if str(x).strip()
    ]
    global_phase0_range = tuple(config.get("global_phase0_range", [0.0, 0.0]))
    global_phase1_range = tuple(config.get("global_phase1_range", [0.0, 0.0]))
    phase_pivot_ppm = config.get("phase_pivot_ppm", None)
    phase_distortion_spectrum_prob = float(config.get("phase_distortion_spectrum_prob", 1.0))
    phase_profile_enabled = any(
        key in config
        for key in (
            "phase_distortion_very_mild_spectrum_prob",
            "phase_distortion_mild_spectrum_prob",
            "phase_distortion_normal_spectrum_prob",
            "phase_distortion_strong_spectrum_prob",
            "very_mild_partial_phase_chance",
            "mild_partial_phase_chance",
            "normal_partial_phase_chance",
            "strong_partial_phase_chance",
        )
    )
    phase_distortion_very_mild_spectrum_prob = float(config.get("phase_distortion_very_mild_spectrum_prob", 0.0))
    phase_distortion_mild_spectrum_prob = float(config.get("phase_distortion_mild_spectrum_prob", 0.0))
    phase_distortion_normal_spectrum_prob = float(config.get("phase_distortion_normal_spectrum_prob", 0.0))
    phase_distortion_strong_spectrum_prob = float(config.get("phase_distortion_strong_spectrum_prob", 0.0))
    very_mild_partial_phase_chance = float(config.get("very_mild_partial_phase_chance", partial_phase_chance))
    very_mild_max_phase_degs = float(config.get("very_mild_max_phase_degs", max_phase_degs))
    very_mild_signal_phase_chance = float(config.get("very_mild_signal_phase_chance", signal_phase_chance))
    very_mild_signal_phase0_range = tuple(config.get("very_mild_signal_phase0_range", signal_phase0_range))
    very_mild_signal_phase1_range = tuple(config.get("very_mild_signal_phase1_range", signal_phase1_range))
    very_mild_global_phase0_range = tuple(config.get("very_mild_global_phase0_range", global_phase0_range))
    very_mild_global_phase1_range = tuple(config.get("very_mild_global_phase1_range", global_phase1_range))
    mild_partial_phase_chance = float(config.get("mild_partial_phase_chance", partial_phase_chance))
    mild_max_phase_degs = float(config.get("mild_max_phase_degs", max_phase_degs))
    mild_signal_phase_chance = float(config.get("mild_signal_phase_chance", signal_phase_chance))
    mild_signal_phase0_range = tuple(config.get("mild_signal_phase0_range", signal_phase0_range))
    mild_signal_phase1_range = tuple(config.get("mild_signal_phase1_range", signal_phase1_range))
    mild_global_phase0_range = tuple(config.get("mild_global_phase0_range", global_phase0_range))
    mild_global_phase1_range = tuple(config.get("mild_global_phase1_range", global_phase1_range))
    normal_partial_phase_chance = float(config.get("normal_partial_phase_chance", partial_phase_chance))
    normal_max_phase_degs = float(config.get("normal_max_phase_degs", max_phase_degs))
    normal_signal_phase_chance = float(config.get("normal_signal_phase_chance", signal_phase_chance))
    normal_signal_phase0_range = tuple(config.get("normal_signal_phase0_range", signal_phase0_range))
    normal_signal_phase1_range = tuple(config.get("normal_signal_phase1_range", signal_phase1_range))
    normal_global_phase0_range = tuple(config.get("normal_global_phase0_range", global_phase0_range))
    normal_global_phase1_range = tuple(config.get("normal_global_phase1_range", global_phase1_range))
    strong_partial_phase_chance = float(config.get("strong_partial_phase_chance", partial_phase_chance))
    strong_max_phase_degs = float(config.get("strong_max_phase_degs", max_phase_degs))
    strong_signal_phase_chance = float(config.get("strong_signal_phase_chance", signal_phase_chance))
    strong_signal_phase0_range = tuple(config.get("strong_signal_phase0_range", signal_phase0_range))
    strong_signal_phase1_range = tuple(config.get("strong_signal_phase1_range", signal_phase1_range))
    strong_global_phase0_range = tuple(config.get("strong_global_phase0_range", global_phase0_range))
    strong_global_phase1_range = tuple(config.get("strong_global_phase1_range", global_phase1_range))
    artifact_spectrum_prob = float(config.get("artifact_spectrum_prob", 0.0))
    artifact_count_range = tuple(int(x) for x in config.get("artifact_count_range", [1, 1]))
    if len(artifact_count_range) != 2:
        raise ValueError("artifact_count_range must contain exactly two integers [min, max].")
    artifact_count_range = (
        min(artifact_count_range[0], artifact_count_range[1]),
        max(artifact_count_range[0], artifact_count_range[1]),
    )
    artifact_concentration_tsv = str(config.get("artifact_concentration_tsv", "metabolites_concentrations.tsv"))
    artifact_source_biospecimens = [
        str(x).strip()
        for x in config.get("artifact_source_biospecimens", ["Blood", "Cerebrospinal Fluid (CSF)"])
        if str(x).strip()
    ]
    artifact_concentration_scale_range = tuple(config.get("artifact_concentration_scale_range", [0.25, 1.0]))
    artifact_candidate_pools = {}
    if artifact_spectrum_prob > 0:
        artifact_candidate_pools = read_artifact_candidate_ranges(
            artifact_concentration_tsv,
            spinbase_data,
            exclude_hmdb_ids=(
                set(core_ranges.keys())
                if panel_mode != "multi_panel"
                else (
                    set(core_panel_hmdb_ids)
                    | {
                        str(row.get("hmdb_id", "")).strip().upper()
                        for rows in noncore_panel_rows_map.values()
                        for row in rows
                        if str(row.get("hmdb_id", "")).strip()
                    }
                )
            ),
            allowed_biospecimens=artifact_source_biospecimens,
            adult_only=True,
        )
        if not any(artifact_candidate_pools.values()):
            print("[WARN] Artifact generation is enabled but no artifact candidates were found.")
    debug_hmdb_ids = [str(x).strip() for x in config.get("debug_hmdb_ids", []) if str(x).strip()]
    input_profiles_tsv = config.get("input_profiles_tsv", None)
    input_profile_order_mode = str(config.get("input_profile_order_mode", "shuffle")).strip().lower()
    if input_profile_order_mode not in {"shuffle", "sequential"}:
        raise ValueError(f"Unsupported input_profile_order_mode: {input_profile_order_mode}")
    input_profile_value_mode = str(config.get("input_profile_value_mode", "height")).strip().lower()
    include_peak_metrics_in_metadata = bool(config.get("include_peak_metrics_in_metadata", True))
    metadata_hmdb_whitelist = [str(x).strip().upper() for x in config.get("metadata_hmdb_whitelist", []) if str(x).strip()]
    metadata_name_whitelist = [str(x).strip().lower() for x in config.get("metadata_name_whitelist", []) if str(x).strip()]

    sqlite_db_path    = config["sqlite_db_path"]
    hdf5_output_path  = config["hdf5_output_path"]
    use_baseline_library = config.get("use_baseline_library", False)
    baseline_library_path = config.get("baseline_library_path", None)
    baseline_scale_range = tuple(config.get("baseline_scale_range", [0.8, 1.2]))
    baseline_warp_strength = float(config.get("baseline_warp_strength", 0.05))
    baseline_warp_knots = int(config.get("baseline_warp_knots", 8))
    baseline_noise_sigma = float(config.get("baseline_noise_sigma", 0.0))
    baseline_mix_prob = float(config.get("baseline_mix_prob", 0.0))
    baseline_mix_alpha_range = tuple(config.get("baseline_mix_alpha_range", [0.3, 0.7]))
    baseline_gain = float(config.get("baseline_gain", 1.0))
    baseline_offset_prob = float(config.get("baseline_offset_prob", 0.7))
    baseline_offset_range = tuple(config.get("baseline_offset_range", [0.0, 0.0]))
    baseline_correct_before_save = bool(
        config.get("baseline_correct_before_save", False)
    )
    store_metabolite_profiles = bool(config.get("store_metabolite_profiles", False))
    use_water_library = bool(config.get("use_water_library", False))
    water_library_path = config.get("water_library_path", None)
    water_gain = float(config.get("water_gain", 1.0))
    # source: the entry as stored, times water_gain. signal_level: the entry's amplitude
    # follows the simulated signal (processing/water_scaling.py); needs a shape library.
    water_amplitude_mode = str(config.get("water_amplitude_mode", "source")).strip().lower()
    if water_amplitude_mode not in {"source", "signal_level"}:
        raise ValueError(f"Unsupported water_amplitude_mode: {water_amplitude_mode}")
    water_warp_strength = float(config.get("water_warp_strength", 0.0))
    water_warp_knots = int(config.get("water_warp_knots", 8))
    water_tilt_range = float(config.get("water_tilt_range", 0.0))
    water_ratio_range = config.get("water_ratio_range", None)

    baseline_entries = []
    if use_baseline_library:
        if not baseline_library_path:
            raise ValueError("use_baseline_library is true but baseline_library_path is not set.")
        baseline_entries = load_baseline_library(baseline_library_path)
        if not baseline_entries:
            raise ValueError("Baseline library is empty; build it before simulation.")
    water_entries = []
    if use_water_library:
        if not water_library_path:
            raise ValueError("use_water_library is true but water_library_path is not set.")
        water_entries = load_water_library(water_library_path)
        if not water_entries:
            raise ValueError("Water library is empty; build it before simulation.")
    water_library_metadata = {}
    if use_water_library and water_amplitude_mode == "signal_level":
        if water_gain != 1.0:
            raise ValueError("water_amplitude_mode signal_level sets the amplitude itself; water_gain must be 1.0.")
        water_library_metadata = load_water_library_metadata(water_library_path)
        water_amplitude = water_library_metadata.get("amplitude") or {}
        if not {"reference_heights", "ratio_range", "gain_transitions_ppm"} <= set(water_amplitude) or any(
                "anchor" not in entry["metadata"] for entry in water_entries):
            raise ValueError(f"{water_library_path} carries no amplitude metadata for signal_level; "
                             "build it with src/pipelines/build_water_shape_library.py.")
    baseline_fit_lam = float(config.get("baseline_fit_lam", 1e8))
    baseline_fit_p = float(config.get("baseline_fit_p", 0.005))
    baseline_fit_iter = int(config.get("baseline_fit_iter", 10))
    save_ppm_min      = config.get("save_ppm_min", None)
    save_ppm_max      = config.get("save_ppm_max", None)
    normalize_peak_heights = config.get("normalize_peak_heights", True)
    if concentration_mode == "integral" and "normalize_peak_heights" not in config:
        normalize_peak_heights = False
    if concentration_mode == "integral" and "reference_scale_mode" not in config:
        reference_scale_mode = "none"

    profiles = None
    if input_profiles_tsv:
        profiles = read_profiles_tsv(input_profiles_tsv)
        if not profiles:
            raise ValueError("input_profiles_tsv is set but no profiles were loaded.")
        if panel_mode == "multi_panel" and core_panel_hmdb_ids:
            filtered_profiles = []
            for sample in profiles:
                filtered_profiles.append({
                    hmdb_id: value
                    for hmdb_id, value in sample.items()
                    if str(hmdb_id).strip().upper() in core_panel_hmdb_ids
                })
            profiles = filtered_profiles
        if input_profile_order_mode == "shuffle" and len(profiles) > 1:
            order = rng.permutation(len(profiles))
            profiles = [profiles[int(idx)] for idx in order]
        if num_spectra > len(profiles):
            num_spectra = len(profiles)

    if num_spectra < 1:
        raise ValueError("num_spectra must be positive after profile selection")
    final_hdf5_path = Path(hdf5_output_path)
    if output_format == "hdf5":
        final_hdf5_path.parent.mkdir(parents=True, exist_ok=True)
        if final_hdf5_path.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists: {final_hdf5_path}; use --overwrite deliberately")
        fd, partial_path = tempfile.mkstemp(
            prefix=final_hdf5_path.name + ".", suffix=".partial", dir=final_hdf5_path.parent)
        os.close(fd)
        hdf5_output_path = partial_path
        with h5py.File(hdf5_output_path, "w") as handle:
            handle.attrs["complete"] = False

    for i in range(num_spectra):
        phase_profile_tier = "none"
        if phase_profile_enabled:
            draw = float(rng.random())
            if draw < phase_distortion_strong_spectrum_prob:
                phase_profile_tier = "strong"
            elif draw < (
                phase_distortion_strong_spectrum_prob
                + phase_distortion_normal_spectrum_prob
            ):
                phase_profile_tier = "normal"
            elif draw < (
                phase_distortion_strong_spectrum_prob
                + phase_distortion_normal_spectrum_prob
                + phase_distortion_mild_spectrum_prob
            ):
                phase_profile_tier = "mild"
            elif draw < (
                phase_distortion_strong_spectrum_prob
                + phase_distortion_normal_spectrum_prob
                + phase_distortion_mild_spectrum_prob
                + phase_distortion_very_mild_spectrum_prob
            ):
                phase_profile_tier = "very_mild"
        elif rng.random() < phase_distortion_spectrum_prob:
            phase_profile_tier = "legacy"
        phase_distortion_enabled = phase_profile_tier != "none"
        multiplet_artifact_enabled_for_spectrum = bool(rng.random() < multiplet_artifact_spectrum_prob)
        if phase_profile_tier == "very_mild":
            effective_partial_phase_chance = very_mild_partial_phase_chance
            effective_max_phase_degs = very_mild_max_phase_degs
            effective_signal_phase_chance = very_mild_signal_phase_chance
            effective_signal_phase0_range = very_mild_signal_phase0_range
            effective_signal_phase1_range = very_mild_signal_phase1_range
            effective_global_phase0_range = very_mild_global_phase0_range
            effective_global_phase1_range = very_mild_global_phase1_range
        elif phase_profile_tier == "mild":
            effective_partial_phase_chance = mild_partial_phase_chance
            effective_max_phase_degs = mild_max_phase_degs
            effective_signal_phase_chance = mild_signal_phase_chance
            effective_signal_phase0_range = mild_signal_phase0_range
            effective_signal_phase1_range = mild_signal_phase1_range
            effective_global_phase0_range = mild_global_phase0_range
            effective_global_phase1_range = mild_global_phase1_range
        elif phase_profile_tier == "normal":
            effective_partial_phase_chance = normal_partial_phase_chance
            effective_max_phase_degs = normal_max_phase_degs
            effective_signal_phase_chance = normal_signal_phase_chance
            effective_signal_phase0_range = normal_signal_phase0_range
            effective_signal_phase1_range = normal_signal_phase1_range
            effective_global_phase0_range = normal_global_phase0_range
            effective_global_phase1_range = normal_global_phase1_range
        elif phase_profile_tier == "strong":
            effective_partial_phase_chance = strong_partial_phase_chance
            effective_max_phase_degs = strong_max_phase_degs
            effective_signal_phase_chance = strong_signal_phase_chance
            effective_signal_phase0_range = strong_signal_phase0_range
            effective_signal_phase1_range = strong_signal_phase1_range
            effective_global_phase0_range = strong_global_phase0_range
            effective_global_phase1_range = strong_global_phase1_range
        elif phase_distortion_enabled:
            effective_partial_phase_chance = float(partial_phase_chance)
            effective_max_phase_degs = float(max_phase_degs)
            effective_signal_phase_chance = float(signal_phase_chance)
            effective_signal_phase0_range = signal_phase0_range
            effective_signal_phase1_range = signal_phase1_range
            effective_global_phase0_range = global_phase0_range
            effective_global_phase1_range = global_phase1_range
        else:
            effective_partial_phase_chance = 0.0
            effective_max_phase_degs = 0.0
            effective_signal_phase_chance = 0.0
            effective_signal_phase0_range = (0.0, 0.0)
            effective_signal_phase1_range = (0.0, 0.0)
            effective_global_phase0_range = (0.0, 0.0)
            effective_global_phase1_range = (0.0, 0.0)
        effective_multiplet_artifact_signal_prob = (
            float(multiplet_artifact_signal_prob) if multiplet_artifact_enabled_for_spectrum else 0.0
        )
        panel_assignment_map: dict[str, str] = {}
        noncore_panel_sampled_info: dict[str, dict] = {}
        csf_anchor_nh_use = dict(csf_anchor_nh)
        if profiles is not None:
            metadata = build_metadata_from_profile(profiles[i], spinbase_data, value_mode=input_profile_value_mode)
            profile_value_map = {str(k).strip().upper(): v for k, v in profiles[i].items()}
            if panel_mode == "multi_panel":
                panel_assignment_map.update({
                    str(hmdb_id).strip().upper(): "core"
                    for hmdb_id in profile_value_map.keys()
                })
            if input_profile_value_mode in {"height", "anchor_height"}:
                concentration_mode_use = "peak"
                normalize_peak_heights_use = False
            else:
                concentration_mode_use = concentration_mode
                normalize_peak_heights_use = normalize_peak_heights
        else:
            metadata = generate_random_metabolite_set(core_ranges, spinbase_data)
            profile_value_map = None
            concentration_mode_use = concentration_mode
            normalize_peak_heights_use = normalize_peak_heights
            if panel_mode == "multi_panel":
                for entry in metadata:
                    parsed = _parse_metabolite_entry(entry)
                    if not parsed:
                        continue
                    hmdb_id, _, _ = parsed
                    panel_assignment_map[str(hmdb_id).strip().upper()] = "core"
        if panel_mode == "multi_panel":
            spinbase_lookup = {
                str(m.get("hmdb_id", "")).strip().upper(): m
                for m in spinbase_data.get("metabolites", [])
                if str(m.get("hmdb_id", "")).strip()
            }
            noncore_metadata, noncore_panel_assignment, noncore_anchor_overrides, noncore_panel_sampled_info = (
                build_metadata_from_noncore_panels(
                    noncore_panel_rows_map,
                    spinbase_lookup=spinbase_lookup,
                    panel_presence_probs=panel_presence_probs,
                    rng=rng,
                )
            )
            metadata.extend(noncore_metadata)
            panel_assignment_map.update(noncore_panel_assignment)
            csf_anchor_nh_use.update(noncore_anchor_overrides)
        metadata, manual_concentration_scales_applied = apply_manual_concentration_scales(
            metadata,
            manual_scales=manual_concentration_scales,
        )
        metadata, constraints_applied = apply_constraints(
            metadata,
            spinbase=spinbase_data,
            constraints=constraints_rules,
            signal_scales=(manual_concentration_scales.get("signal_scales", {}) if manual_concentration_scales else {}),
        )

        artifact_entries: list[dict] = []
        if artifact_candidate_pools and rng.random() < artifact_spectrum_prob:
            candidate_pairs = [
                (biospecimen, candidate)
                for biospecimen, candidates in artifact_candidate_pools.items()
                for candidate in candidates
            ]
            if candidate_pairs:
                requested_count = int(rng.integers(artifact_count_range[0], artifact_count_range[1] + 1))
                rng.shuffle(candidate_pairs)
                chosen_pairs = []
                chosen_hmdb_ids = set()
                for biospecimen, candidate in candidate_pairs:
                    artifact_hmdb = str(candidate["hmdb_id"]).strip().upper()
                    if artifact_hmdb in chosen_hmdb_ids:
                        continue
                    chosen_hmdb_ids.add(artifact_hmdb)
                    chosen_pairs.append((biospecimen, candidate))
                    if len(chosen_pairs) >= requested_count:
                        break

                for chosen_biospecimen, chosen_candidate in chosen_pairs:
                    source_min = float(chosen_candidate["min_uM"])
                    source_max = float(chosen_candidate["max_uM"])
                    low_positive = max(source_min, 1e-6)
                    if low_positive > source_max:
                        low_positive = max(min(source_max, 1e-6), 1e-6)
                    if source_max > low_positive > 0:
                        sampled_concentration = float(np.exp(rng.uniform(np.log(low_positive), np.log(source_max))))
                    else:
                        sampled_concentration = float(max(source_max, low_positive))
                    denom = max(source_max - low_positive, 1e-12)
                    normalized_rank = float(np.clip((sampled_concentration - low_positive) / denom, 0.0, 1.0))
                    effective_concentration = choose_artifact_effective_concentration(
                        metadata,
                        normalized_rank=normalized_rank,
                        scale_range=artifact_concentration_scale_range,
                        rng=rng,
                    )
                    if effective_concentration <= 0:
                        continue
                    artifact_hmdb = str(chosen_candidate["hmdb_id"]).strip().upper()
                    artifact_obj = next(
                        (
                            m for m in spinbase_data.get("metabolites", [])
                            if str(m.get("hmdb_id", "")).strip().upper() == artifact_hmdb
                        ),
                        None,
                    )
                    if artifact_obj:
                        metadata.append({(artifact_hmdb, float(effective_concentration)): artifact_obj.get("signals", "")})
                        artifact_entries.append({
                            "hmdb_id": artifact_hmdb,
                            "name": chosen_candidate["name"],
                            "biospecimen": chosen_biospecimen,
                            "source_min_uM": source_min,
                            "source_max_uM": source_max,
                            "sampled_concentration_uM": float(sampled_concentration),
                            "effective_concentration_sim": float(effective_concentration),
                            "sampling_mode": "log_uniform_rank_mapped",
                        })

        record_gamma_range, record_sigma_range = gamma_range, sigma_range
        line_shape_metadata = {}
        if line_shape_pairs:
            # A degenerate range still consumes one draw per signal, so every other draw is unchanged.
            pick = int(line_shape_stream(seed_val, i).integers(len(line_shape_pairs)))
            pair = line_shape_pairs[pick]
            record_gamma_range = (float(pair["gamma_ppm"]), float(pair["gamma_ppm"]))
            record_sigma_range = (float(pair["sigma_ppm"]), float(pair["sigma_ppm"]))
            line_shape_metadata = {"mode": line_shape_mode, "pair_index": pick, "source": pair.get("source"),
                                   "gamma_ppm": record_gamma_range[0], "sigma_ppm": record_sigma_range[0]}

        if store_metabolite_profiles:
            ppm_axis, intensity, metabolite_metrics, metabolite_profiles, standard_signals = simulate_spectrum(
                spinbase_data=spinbase_data,
                metabolites_with_conc=metadata,
                standard_alias=standard_alias,
                standard_concentration=standard_concentration,
                standard_scale_factor=((manual_concentration_scales.get("metabolite_scales", {}) if manual_concentration_scales else {}).get(str(standard_alias).strip().upper(), 1.0)),
                csf_anchor_nh=csf_anchor_nh_use,
                signal_manual_positions=signal_manual_positions,
                signal_intensity_scales=(manual_concentration_scales.get("signal_scales", {}) if manual_concentration_scales else {}),
                freq_mhz=freq_mhz,
                ppm_min=ppm_min,
                ppm_max=ppm_max,
                n_points=n_points,
                gamma_range=record_gamma_range,
                sigma_range=record_sigma_range,
                shift_random=shift_random,
                intra_signal_shift_range=intra_signal_shift_range,
                noise_level=noise_level,
                noise_colored_strength=noise_colored_strength,
                noise_colored_window=noise_colored_window,
                parallel=parallel,
                max_workers=config.get("max_workers"),
                use_nh_amplitude=use_nh_amplitude,
                partial_phase_chance=effective_partial_phase_chance,
                max_phase_degs=effective_max_phase_degs,
                signal_phase_chance=effective_signal_phase_chance,
                signal_phase0_range=effective_signal_phase0_range,
                signal_phase1_range=effective_signal_phase1_range,
                multiplet_artifact_signal_prob=effective_multiplet_artifact_signal_prob,
                multiplet_phase0_range=multiplet_phase0_range,
                multiplet_phase1_range=multiplet_phase1_range,
                multiplet_subpeak_flip_prob=multiplet_subpeak_flip_prob,
                multiplet_subpeak_flip_phase0_range=multiplet_subpeak_flip_phase0_range,
                multiplet_subpeak_flip_mode=multiplet_subpeak_flip_mode,
                multiplet_flip_prob=multiplet_flip_prob,
                multiplet_flip_phase0_range=multiplet_flip_phase0_range,
                multiplet_subpeak_balance_sigma=multiplet_subpeak_balance_sigma,
                multiplet_ripple_prob=multiplet_ripple_prob,
                multiplet_ripple_amp_range=multiplet_ripple_amp_range,
                multiplet_ripple_freq_range=multiplet_ripple_freq_range,
                multiplet_ripple_width_range=multiplet_ripple_width_range,
                multiplet_artifact_min_peaks=multiplet_artifact_min_peaks,
                multiplet_artifact_name_whitelist=multiplet_artifact_name_whitelist,
                multiplet_artifact_hmdb_whitelist=multiplet_artifact_hmdb_whitelist,
                multiplet_artifact_signal_whitelist=multiplet_artifact_signal_whitelist,
                global_phase0_range=effective_global_phase0_range,
                global_phase1_range=effective_global_phase1_range,
                phase_pivot_ppm=phase_pivot_ppm,
                normalize_peak_heights=normalize_peak_heights_use,
                concentration_mode=concentration_mode_use,
                return_profiles=True,
                return_standard_signals=True,
            )
        else:
            ppm_axis, intensity, metabolite_metrics, standard_signals = simulate_spectrum(
                spinbase_data=spinbase_data,
                metabolites_with_conc=metadata,
                standard_alias=standard_alias,
                standard_concentration=standard_concentration,
                standard_scale_factor=((manual_concentration_scales.get("metabolite_scales", {}) if manual_concentration_scales else {}).get(str(standard_alias).strip().upper(), 1.0)),
                csf_anchor_nh=csf_anchor_nh_use,
                signal_manual_positions=signal_manual_positions,
                signal_intensity_scales=(manual_concentration_scales.get("signal_scales", {}) if manual_concentration_scales else {}),
                freq_mhz=freq_mhz,
                ppm_min=ppm_min,
                ppm_max=ppm_max,
                n_points=n_points,
                gamma_range=record_gamma_range,
                sigma_range=record_sigma_range,
                shift_random=shift_random,
                intra_signal_shift_range=intra_signal_shift_range,
                noise_level=noise_level,
                noise_colored_strength=noise_colored_strength,
                noise_colored_window=noise_colored_window,
                parallel=parallel,
                max_workers=config.get("max_workers"),
                use_nh_amplitude=use_nh_amplitude,
                partial_phase_chance=effective_partial_phase_chance,
                max_phase_degs=effective_max_phase_degs,
                signal_phase_chance=effective_signal_phase_chance,
                signal_phase0_range=effective_signal_phase0_range,
                signal_phase1_range=effective_signal_phase1_range,
                multiplet_artifact_signal_prob=effective_multiplet_artifact_signal_prob,
                multiplet_phase0_range=multiplet_phase0_range,
                multiplet_phase1_range=multiplet_phase1_range,
                multiplet_subpeak_flip_prob=multiplet_subpeak_flip_prob,
                multiplet_subpeak_flip_phase0_range=multiplet_subpeak_flip_phase0_range,
                multiplet_subpeak_flip_mode=multiplet_subpeak_flip_mode,
                multiplet_flip_prob=multiplet_flip_prob,
                multiplet_flip_phase0_range=multiplet_flip_phase0_range,
                multiplet_subpeak_balance_sigma=multiplet_subpeak_balance_sigma,
                multiplet_ripple_prob=multiplet_ripple_prob,
                multiplet_ripple_amp_range=multiplet_ripple_amp_range,
                multiplet_ripple_freq_range=multiplet_ripple_freq_range,
                multiplet_ripple_width_range=multiplet_ripple_width_range,
                multiplet_artifact_min_peaks=multiplet_artifact_min_peaks,
                multiplet_artifact_name_whitelist=multiplet_artifact_name_whitelist,
                multiplet_artifact_hmdb_whitelist=multiplet_artifact_hmdb_whitelist,
                multiplet_artifact_signal_whitelist=multiplet_artifact_signal_whitelist,
                global_phase0_range=effective_global_phase0_range,
                global_phase1_range=effective_global_phase1_range,
                phase_pivot_ppm=phase_pivot_ppm,
                normalize_peak_heights=normalize_peak_heights_use,
                concentration_mode=concentration_mode_use,
                return_standard_signals=True,
            )
            metabolite_profiles = None

        # Scale whole spectrum so the reference peak hits target ppm and amplitude.
        if reference_scale_mode == "none":
            ref_shift = 0.0
            scale_factor = 1.0
        elif reference_scale_mode == "integral":
            ppm_axis, intensity, ref_shift, scale_factor = scale_spectrum_by_reference_integral(
                spinbase_json_path=spinbase_json_path,
                ppm_array=ppm_axis,
                intensity_array=intensity,
                reference_alias=standard_alias,
                window=reference_window,
                target_ppm=reference_target_ppm,
                target_concentration=reference_target_concentration,
                target_integral=reference_target_integral,
            )
        else:
            ppm_axis, intensity, ref_shift, scale_factor = scale_spectrum_by_reference(
                spinbase_json_path=spinbase_json_path,
                ppm_array=ppm_axis,
                intensity_array=intensity,
                reference_alias=standard_alias,
                window=reference_window,
                target_ppm=reference_target_ppm,
                target_amp=reference_target_amp,
            )
        if metabolite_profiles:
            for hmdb_id, prof in metabolite_profiles.items():
                metabolite_profiles[hmdb_id] = prof * scale_factor

        metabolite_metrics_scaled = {}
        for hmdb_id, metrics in metabolite_metrics.items():
            if isinstance(metrics, dict):
                peak = metrics.get("peak_max")
                integral = metrics.get("integral")
                signals_shifted = metrics.get("signals_shifted", [])
                anchor_val = metrics.get("anchor")
                anchor_shifted = metrics.get("anchor_shifted")
            else:
                peak = metrics
                integral = None
                signals_shifted = []
                anchor_val = None
                anchor_shifted = None
            metabolite_metrics_scaled[hmdb_id] = {
                "peak_max": peak * scale_factor if peak is not None else None,
                "integral": integral * scale_factor if integral is not None else None,
                "signals_shifted": signals_shifted,
                "anchor": anchor_val,
                "anchor_shifted": anchor_shifted,
            }
        water_base = None
        water_metadata = {}
        if use_water_library:
            water_entry = water_entries[i % len(water_entries)]
            water_scaling = {}
            if water_amplitude_mode == "signal_level":
                water_base, water_scaling = signal_scaled_water(
                    ppm_axis, water_entry, water_library_metadata["amplitude"], intensity,
                    water_stream(seed_val, i), warp_strength=water_warp_strength,
                    warp_knots=water_warp_knots, tilt_range=water_tilt_range, ratio_range=water_ratio_range)
            else:
                water_base = resample_baseline(water_entry["ppm"], water_entry["water"], ppm_axis)
            if water_gain != 1.0:
                water_base = water_base * water_gain
            intensity = intensity + water_base
            water_metadata = {
                "water_id": water_entry.get("id"),
                "water_gain": float(water_gain),
                "water_selection_mode": "sequential",
            }
            entry_meta = water_entry.get("metadata")
            if isinstance(entry_meta, dict):
                water_metadata.update(entry_meta)
            if water_scaling:
                water_metadata.update({"water_amplitude_mode": water_amplitude_mode,
                                       "water_stream": [int(seed_val), int(i), WATER_STREAM], **water_scaling})
        baseline_metadata = {}
        if use_baseline_library:
            base_entry = baseline_entries[rng.integers(len(baseline_entries))]
            baseline = resample_baseline(base_entry["ppm"], base_entry["baseline"], ppm_axis)
            baseline_ids = [base_entry["id"]]

            if baseline_mix_prob > 0 and len(baseline_entries) > 1 and rng.random() < baseline_mix_prob:
                alt_entry = baseline_entries[rng.integers(len(baseline_entries))]
                if alt_entry["id"] != base_entry["id"]:
                    baseline_alt = resample_baseline(alt_entry["ppm"], alt_entry["baseline"], ppm_axis)
                    alpha = rng.uniform(baseline_mix_alpha_range[0], baseline_mix_alpha_range[1])
                    baseline = alpha * baseline + (1.0 - alpha) * baseline_alt
                    baseline_ids.append(alt_entry["id"])
                    baseline_metadata["baseline_mix_alpha"] = float(alpha)

            baseline, augment_meta = augment_baseline(
                ppm_axis,
                baseline,
                rng,
                scale_range=baseline_scale_range,
                warp_strength=baseline_warp_strength,
                warp_knots=baseline_warp_knots,
                noise_sigma=baseline_noise_sigma,
                offset_prob=baseline_offset_prob,
                offset_range=baseline_offset_range,
            )
            if baseline_gain != 1.0:
                baseline = baseline * baseline_gain
            intensity = intensity + baseline
            baseline_metadata.update(augment_meta)
            baseline_metadata["baseline_gain"] = float(baseline_gain)
            baseline_metadata["baseline_ids"] = baseline_ids

        # Apply ASLS baseline correction right before saving only if enabled
        if baseline_correct_before_save:
            baseline_fit = baseline_asls(
                intensity,
                lam=baseline_fit_lam,
                p=baseline_fit_p,
                niter=baseline_fit_iter,
            )
            intensity = intensity - baseline_fit
            baseline_metadata["baseline_corrected"] = True
        else:
            baseline_metadata["baseline_corrected"] = False
        if save_ppm_min is not None or save_ppm_max is not None:
            low = np.min(ppm_axis) if save_ppm_min is None else save_ppm_min
            high = np.max(ppm_axis) if save_ppm_max is None else save_ppm_max
            low, high = (low, high) if low <= high else (high, low)
            mask = (ppm_axis >= low) & (ppm_axis <= high)
            ppm_axis = ppm_axis[mask]
            intensity = intensity[mask]
            if water_base is not None:
                water_base = water_base[mask]
            if metabolite_profiles:
                for hmdb_id, prof in metabolite_profiles.items():
                    metabolite_profiles[hmdb_id] = prof[mask]
        metabolites_used = []
        artifact_lookup = {entry["hmdb_id"]: entry for entry in artifact_entries}
        for m in metadata:
            parsed = _parse_metabolite_entry(m)
            if not parsed:
                continue
            hmdb_id, conc, signals = parsed
            metrics = metabolite_metrics_scaled.get(hmdb_id, {})
            hmdb_key = str(hmdb_id).strip().upper()
            anchor_val = metrics.get("anchor_shifted")
            if anchor_val is None:
                anchor_val = _anchor_from_shifted_signals(
                    metrics.get("signals_shifted") or [],
                    metrics.get("anchor"),
                )
            metabolites_used.append({
                "hmdb_id": hmdb_id,
                "name": name_lookup.get(hmdb_key, ""),
                "anchor": float(anchor_val) if isinstance(anchor_val, (int, float)) else anchor_val,
                "signals": metrics.get("signals_shifted") or signals,
                "concentration": conc,
                "artifact": hmdb_key in artifact_lookup,
            })
            panel_name = panel_assignment_map.get(hmdb_key)
            if panel_name:
                metabolites_used[-1]["panel"] = panel_name
            sampled_info = noncore_panel_sampled_info.get(hmdb_key)
            if sampled_info:
                metabolites_used[-1]["panel_presence_prob"] = sampled_info.get("presence_prob")
                metabolites_used[-1]["anchor_ppm_auto"] = sampled_info.get("anchor_ppm_auto")
                metabolites_used[-1]["anchor_height_sampled"] = sampled_info.get("anchor_height_sampled")
            scale_info = manual_concentration_scales_applied.get(hmdb_key)
            if scale_info:
                metabolites_used[-1]["manual_concentration_scale_factor"] = scale_info["scale_factor"]
                metabolites_used[-1]["manual_concentration_scale_percent"] = scale_info["scale_percent"]
                metabolites_used[-1]["original_concentration"] = scale_info["original_concentration"]
            if profile_value_map is not None:
                raw_val = profile_value_map.get(str(hmdb_id).strip().upper())
                if raw_val is not None:
                    try:
                        raw_val_f = float(raw_val)
                    except (TypeError, ValueError):
                        raw_val_f = None
                    if raw_val_f is not None:
                        metabolites_used[-1]["profile_value"] = raw_val_f
                        metabolites_used[-1]["profile_value_mode"] = input_profile_value_mode
                        if input_profile_value_mode == "anchor_height":
                            metabolites_used[-1]["anchor_height"] = raw_val_f
                        elif input_profile_value_mode == "height":
                            metabolites_used[-1]["height"] = raw_val_f
            if include_peak_metrics_in_metadata:
                metabolites_used[-1]["peak_max"] = metrics.get("peak_max")
                metabolites_used[-1]["integral"] = metrics.get("integral")
        if metadata_hmdb_whitelist or metadata_name_whitelist:
            filtered = []
            for m in metabolites_used:
                keep = True
                if metadata_hmdb_whitelist:
                    keep = (str(m.get("hmdb_id", "")).strip().upper() in metadata_hmdb_whitelist)
                if keep and metadata_name_whitelist:
                    keep = (str(m.get("name", "")).strip().lower() in metadata_name_whitelist)
                if keep:
                    filtered.append(m)
            metabolites_used = filtered
        metabolites_used = filter_metabolites_by_ppm(
            metabolites_used, ref_shift, save_ppm_min, save_ppm_max
        )
        standard_signals = filter_signals_by_ppm(standard_signals, save_ppm_min, save_ppm_max)
        if ref_shift:
            for m in metabolites_used:
                m["signals"] = _apply_reference_shift_to_signals(m.get("signals", []), ref_shift)
                if isinstance(m.get("anchor"), (int, float)):
                    m["anchor"] = float(m["anchor"]) - ref_shift
            standard_signals = _apply_reference_shift_to_signals(standard_signals, ref_shift)
        if metabolite_profiles:
            keep_ids = {m["hmdb_id"] for m in metabolites_used}
            metabolite_profiles = {k: v for k, v in metabolite_profiles.items() if k in keep_ids}
        if debug_hmdb_ids:
            debug_lookup = {m["hmdb_id"]: m.get("concentration") for m in metabolites_used}
            for hmdb_id in debug_hmdb_ids:
                print(f"[DEBUG] {spectrum_group_name(i)} {hmdb_id} concentration={debug_lookup.get(hmdb_id)}")
        standard_used = None
        if standard_alias and standard_signals:
            standard_anchor = _anchor_from_shifted_signals(standard_signals, reference_target_ppm)
            standard_used = {
                "hmdb_id": standard_alias,
                "name": standard_alias,
                "anchor": float(standard_anchor) if isinstance(standard_anchor, (int, float)) else standard_anchor,
                "signals": standard_signals,
                "concentration": float(standard_concentration),
                "standard": True,
                "artifact": False,
            }
        metabolites_used_map = {
            str(m.get("hmdb_id", "")).strip().upper(): m
            for m in metabolites_used
            if str(m.get("hmdb_id", "")).strip()
        }
        artifact_metadata = []
        for artifact_info_in in artifact_entries:
            hmdb_key = str(artifact_info_in.get("hmdb_id", "")).strip().upper()
            metrics = metabolite_metrics_scaled.get(hmdb_key, {})
            matched = metabolites_used_map.get(hmdb_key)
            signals_full = metrics.get("signals_shifted") or []
            if ref_shift:
                signals_full = _apply_reference_shift_to_signals(signals_full, ref_shift)
            anchor_val = metrics.get("anchor_shifted")
            if anchor_val is None:
                anchor_val = _anchor_from_shifted_signals(signals_full, metrics.get("anchor"))
            elif isinstance(anchor_val, (int, float)) and ref_shift:
                anchor_val = float(anchor_val) - ref_shift
            artifact_info = dict(artifact_info_in)
            artifact_info["anchor"] = matched.get("anchor") if matched else anchor_val
            artifact_info["signals"] = matched.get("signals", []) if matched else signals_full
            artifact_info["peak_max"] = metrics.get("peak_max")
            artifact_info["integral"] = metrics.get("integral")
            artifact_info["present_in_saved_region"] = bool(matched)
            artifact_metadata.append(artifact_info)
        spectrum_metadata = {
            "spectrum_id": i,
            "panel_mode": panel_mode,
            "panel_presence_probs": panel_presence_probs,
            "metabolites_used": metabolites_used,
            "reference_shift": ref_shift,
            "reference_scale_mode": reference_scale_mode,
            "reference_scale_factor": scale_factor,
            "standard_alias": standard_alias,
            "standard_concentration": standard_concentration,
            "standard_signals": standard_signals,
            "standard_used": standard_used,
            "phase": {
                "enabled_for_spectrum": phase_distortion_enabled,
                "profile_tier": phase_profile_tier,
                "phase_distortion_spectrum_prob": float(phase_distortion_spectrum_prob),
                "phase_distortion_very_mild_spectrum_prob": float(phase_distortion_very_mild_spectrum_prob),
                "phase_distortion_mild_spectrum_prob": float(phase_distortion_mild_spectrum_prob),
                "phase_distortion_normal_spectrum_prob": float(phase_distortion_normal_spectrum_prob),
                "phase_distortion_strong_spectrum_prob": float(phase_distortion_strong_spectrum_prob),
                "partial_phase_chance": float(effective_partial_phase_chance),
                "max_phase_degs": float(effective_max_phase_degs),
                "signal_phase_chance": float(effective_signal_phase_chance),
                "signal_phase0_range": [float(effective_signal_phase0_range[0]), float(effective_signal_phase0_range[1])],
                "signal_phase1_range": [float(effective_signal_phase1_range[0]), float(effective_signal_phase1_range[1])],
                "multiplet_artifact_enabled_for_spectrum": multiplet_artifact_enabled_for_spectrum,
                "multiplet_artifact_spectrum_prob": float(multiplet_artifact_spectrum_prob),
                "multiplet_artifact_signal_prob": float(effective_multiplet_artifact_signal_prob),
                "multiplet_phase0_range": [float(multiplet_phase0_range[0]), float(multiplet_phase0_range[1])],
                "multiplet_phase1_range": [float(multiplet_phase1_range[0]), float(multiplet_phase1_range[1])],
                "multiplet_subpeak_flip_prob": float(multiplet_subpeak_flip_prob),
                "multiplet_subpeak_flip_phase0_range": [float(multiplet_subpeak_flip_phase0_range[0]), float(multiplet_subpeak_flip_phase0_range[1])],
                "multiplet_subpeak_flip_mode": multiplet_subpeak_flip_mode,
                "multiplet_flip_prob": float(multiplet_flip_prob),
                "multiplet_flip_phase0_range": [float(multiplet_flip_phase0_range[0]), float(multiplet_flip_phase0_range[1])],
                "multiplet_subpeak_balance_sigma": float(multiplet_subpeak_balance_sigma),
                "multiplet_ripple_prob": float(multiplet_ripple_prob),
                "multiplet_ripple_amp_range": [float(multiplet_ripple_amp_range[0]), float(multiplet_ripple_amp_range[1])],
                "multiplet_ripple_freq_range": [float(multiplet_ripple_freq_range[0]), float(multiplet_ripple_freq_range[1])],
                "multiplet_ripple_width_range": [float(multiplet_ripple_width_range[0]), float(multiplet_ripple_width_range[1])],
                "multiplet_artifact_min_peaks": int(multiplet_artifact_min_peaks),
                "multiplet_artifact_name_whitelist": multiplet_artifact_name_whitelist,
                "multiplet_artifact_hmdb_whitelist": multiplet_artifact_hmdb_whitelist,
                "multiplet_artifact_signal_whitelist": multiplet_artifact_signal_whitelist,
                "global_phase0_range": [float(effective_global_phase0_range[0]), float(effective_global_phase0_range[1])],
                "global_phase1_range": [float(effective_global_phase1_range[0]), float(effective_global_phase1_range[1])],
                "phase_pivot_ppm": float(phase_pivot_ppm) if phase_pivot_ppm is not None else None,
            },
            "artifacts": artifact_metadata,
            "noncore_panel_sampled_info": noncore_panel_sampled_info,
            "manual_concentration_scales_applied": manual_concentration_scales_applied,
            "constraints_applied": constraints_applied,
            "artifact_count_range": [int(artifact_count_range[0]), int(artifact_count_range[1])],
            "reference_target_amp": reference_target_amp,
            "concentration_mode": concentration_mode_use,
            "configured_concentration_mode": concentration_mode,
            "use_nh_amplitude": use_nh_amplitude,
            "baseline": baseline_metadata,
        }
        if water_metadata:
            spectrum_metadata["water"] = water_metadata
        if line_shape_metadata:
            spectrum_metadata["line_shape"] = line_shape_metadata

        if output_format == "sqlite":
            output_dir = "simulated_spectra_db"
            os.makedirs(output_dir, exist_ok=True)

            ppm_file_path = os.path.join(output_dir, f"{spectrum_group_name(i)}_ppm.npy")
            intensity_file_path = os.path.join(output_dir, f"{spectrum_group_name(i)}_intensity.npy")

            np.save(ppm_file_path, ppm_axis)
            np.save(intensity_file_path, intensity)

            store_spectrum_in_sqlite(
                db_path=sqlite_db_path,
                spectrum_id=i,
                ppm_file_path=ppm_file_path,
                intensity_file_path=intensity_file_path,
                metadata=spectrum_metadata
            )

        elif output_format == "hdf5":
            store_spectrum_in_hdf5(
                hdf5_path=hdf5_output_path,
                spectrum_id=i,
                ppm_axis=ppm_axis,
                intensity=intensity,
                metadata=spectrum_metadata,
                water=water_base,
                metabolite_profiles=metabolite_profiles,
            )
        else:
            print(f"[ERROR] Unsupported output_format: {output_format}")
            return

    dataset_metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "output_format": output_format,
        "hdf5_output_path": str(final_hdf5_path),
        "num_spectra": num_spectra,
        "seed_rng": seed_val,
        "parallel": parallel,
        "rng_scheme": "parent-MT19937_signal-PCG64-v1",
        "resolved_config": config,
        "provenance": provenance,
        "ppm_min": ppm_min,
        "ppm_max": ppm_max,
        "n_points": n_points,
        "full_ppm_min": full_ppm_min,
        "full_ppm_max": full_ppm_max,
        "full_n_points": full_n_points,
        "auto_adjust_n_points": auto_adjust_n_points,
        "ppm_step": ppm_step,
        "save_ppm_min": save_ppm_min,
        "save_ppm_max": save_ppm_max,
        "freq_mhz": freq_mhz,
        "gamma_range": gamma_range,
        "sigma_range": sigma_range,
        "shift_random": shift_random,
        "intra_signal_shift_range": list(intra_signal_shift_range),
        "noise_level": noise_level,
        "noise_colored_strength": noise_colored_strength,
        "noise_colored_window": noise_colored_window,
        "partial_phase_chance": partial_phase_chance,
        "max_phase_degs": max_phase_degs,
        "signal_phase_chance": signal_phase_chance,
        "signal_phase0_range": signal_phase0_range,
        "signal_phase1_range": signal_phase1_range,
        "phase_distortion_very_mild_spectrum_prob": phase_distortion_very_mild_spectrum_prob,
        "phase_distortion_mild_spectrum_prob": phase_distortion_mild_spectrum_prob,
        "phase_distortion_normal_spectrum_prob": phase_distortion_normal_spectrum_prob,
        "phase_distortion_strong_spectrum_prob": phase_distortion_strong_spectrum_prob,
        "very_mild_partial_phase_chance": very_mild_partial_phase_chance,
        "very_mild_max_phase_degs": very_mild_max_phase_degs,
        "very_mild_signal_phase_chance": very_mild_signal_phase_chance,
        "very_mild_signal_phase0_range": very_mild_signal_phase0_range,
        "very_mild_signal_phase1_range": very_mild_signal_phase1_range,
        "very_mild_global_phase0_range": very_mild_global_phase0_range,
        "very_mild_global_phase1_range": very_mild_global_phase1_range,
        "mild_partial_phase_chance": mild_partial_phase_chance,
        "mild_max_phase_degs": mild_max_phase_degs,
        "mild_signal_phase_chance": mild_signal_phase_chance,
        "mild_signal_phase0_range": mild_signal_phase0_range,
        "mild_signal_phase1_range": mild_signal_phase1_range,
        "mild_global_phase0_range": mild_global_phase0_range,
        "mild_global_phase1_range": mild_global_phase1_range,
        "normal_partial_phase_chance": normal_partial_phase_chance,
        "normal_max_phase_degs": normal_max_phase_degs,
        "normal_signal_phase_chance": normal_signal_phase_chance,
        "normal_signal_phase0_range": normal_signal_phase0_range,
        "normal_signal_phase1_range": normal_signal_phase1_range,
        "normal_global_phase0_range": normal_global_phase0_range,
        "normal_global_phase1_range": normal_global_phase1_range,
        "strong_partial_phase_chance": strong_partial_phase_chance,
        "strong_max_phase_degs": strong_max_phase_degs,
        "strong_signal_phase_chance": strong_signal_phase_chance,
        "strong_signal_phase0_range": strong_signal_phase0_range,
        "strong_signal_phase1_range": strong_signal_phase1_range,
        "strong_global_phase0_range": strong_global_phase0_range,
        "strong_global_phase1_range": strong_global_phase1_range,
        "multiplet_artifact_spectrum_prob": multiplet_artifact_spectrum_prob,
        "multiplet_artifact_signal_prob": multiplet_artifact_signal_prob,
        "multiplet_phase0_range": multiplet_phase0_range,
        "multiplet_phase1_range": multiplet_phase1_range,
        "multiplet_subpeak_flip_prob": multiplet_subpeak_flip_prob,
        "multiplet_subpeak_flip_phase0_range": multiplet_subpeak_flip_phase0_range,
        "multiplet_subpeak_flip_mode": multiplet_subpeak_flip_mode,
        "multiplet_flip_prob": multiplet_flip_prob,
        "multiplet_flip_phase0_range": multiplet_flip_phase0_range,
        "multiplet_subpeak_balance_sigma": multiplet_subpeak_balance_sigma,
        "multiplet_ripple_prob": multiplet_ripple_prob,
        "multiplet_ripple_amp_range": multiplet_ripple_amp_range,
        "multiplet_ripple_freq_range": multiplet_ripple_freq_range,
        "multiplet_ripple_width_range": multiplet_ripple_width_range,
        "multiplet_artifact_min_peaks": multiplet_artifact_min_peaks,
        "multiplet_artifact_name_whitelist": multiplet_artifact_name_whitelist,
        "multiplet_artifact_hmdb_whitelist": multiplet_artifact_hmdb_whitelist,
        "multiplet_artifact_signal_whitelist": multiplet_artifact_signal_whitelist,
        "global_phase0_range": global_phase0_range,
        "global_phase1_range": global_phase1_range,
        "phase_pivot_ppm": phase_pivot_ppm,
        "phase_distortion_spectrum_prob": phase_distortion_spectrum_prob,
        "artifact_spectrum_prob": artifact_spectrum_prob,
        "artifact_count_range": artifact_count_range,
        "artifact_concentration_tsv": artifact_concentration_tsv,
        "artifact_spinbase_json_path": artifact_spinbase_json_path,
        "artifact_source_biospecimens": artifact_source_biospecimens,
        "artifact_concentration_scale_range": artifact_concentration_scale_range,
        "standard_alias": standard_alias,
        "standard_concentration": standard_concentration,
        "reference_scale_mode": reference_scale_mode,
        "reference_target_amp": reference_target_amp,
        "reference_target_ppm": reference_target_ppm,
        "reference_window": reference_window,
        "concentration_mode": concentration_mode,
        "normalize_peak_heights": normalize_peak_heights,
        "input_profiles_tsv": input_profiles_tsv,
        "input_profile_value_mode": input_profile_value_mode,
        "use_water_library": use_water_library,
        "water_library_path": water_library_path,
        "water_gain": water_gain,
        "water_selection_mode": "sequential",
        "water_amplitude_mode": water_amplitude_mode,
        "line_shape_mode": line_shape_mode,
        **({"line_shape_pairs": {**line_shape_info, "count": len(line_shape_pairs)}}
           if line_shape_mode == "tsp_pairs" else {}),
        **({"water_augmentation": {"warp_strength": water_warp_strength, "warp_knots": water_warp_knots,
                                   "tilt_range": water_tilt_range, "ratio_range": water_ratio_range},
            "water_library_metadata": water_library_metadata}
           if water_amplitude_mode == "signal_level" else {}),
        "constraints_yaml_path": config.get("constraints_yaml_path", None),
        "use_baseline_library": use_baseline_library,
        "baseline_library_path": baseline_library_path,
        "baseline_gain": baseline_gain,
        "baseline_fit_lam": baseline_fit_lam,
        "baseline_fit_p": baseline_fit_p,
        "baseline_fit_iter": baseline_fit_iter,
        "baseline_correct_before_save": baseline_correct_before_save,
    }
    if output_format == "hdf5":
        with h5py.File(hdf5_output_path, "a") as handle:
            actual_count = sum(key.startswith("spectrum_") for key in handle)
            if actual_count != num_spectra:
                raise RuntimeError(f"Incomplete output: {actual_count}/{num_spectra}")
            dataset_metadata["actual_count"] = actual_count
            dataset_metadata["complete"] = True
            handle.attrs["dataset_metadata"] = json.dumps(dataset_metadata)
            handle.attrs["complete"] = True
        if args.overwrite:
            os.replace(hdf5_output_path, final_hdf5_path)
        else:
            # Atomic no-clobber publication, including competing writers.
            os.link(hdf5_output_path, final_hdf5_path)
            os.unlink(hdf5_output_path)
        write_dataset_metadata_json(str(final_hdf5_path), dataset_metadata)

    print(f"[INFO] Generated and stored {num_spectra} spectra.")

    # Optional quick check: plot last one with baseline fit
    plot_last = bool(config.get("plot_last_spectrum", False))
    if plot_last:
        baseline_fit = baseline_asls(
            intensity,
            lam=baseline_fit_lam,
            p=baseline_fit_p,
            niter=baseline_fit_iter,
        )
        plot_spectrum(ppm_axis, intensity, title="Last Spectrum Example", baseline=baseline_fit)

if __name__ == "__main__":
    main()

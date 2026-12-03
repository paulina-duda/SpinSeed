#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate liver-like ppm-domain spectra from the liver simulation panel."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spinforge_simulator import (  # noqa: E402
    apply_phase_distortion,
    merge_spinbases,
    read_spinbase,
    scale_spectrum_by_reference,
    scale_spectrum_by_reference_integral,
    voigt_profile,
)
from processing.baseline_augment import augment_baseline, resample_baseline  # noqa: E402
from processing.baseline_fit import arpls_baseline  # noqa: E402
from processing.baseline_library import load_baseline_library  # noqa: E402
from processing.residual_texture_library import load_residual_texture_library  # noqa: E402
from processing.water_library import load_water_library  # noqa: E402
from run_deeppicker_on_h5 import DEFAULT_DEEP_BUILD, run_deeppicker_h5_streaming  # noqa: E402
from spinforge_paths import DATA_ROOT, expand_data_paths
from spinforge_h5 import spectrum_group_name


DEFAULT_CONFIG = ROOT / "config.yaml"
DEFAULT_PANEL = REPO_ROOT / "data/metabolites_lists/liver_simulation_panel.tsv"
DEFAULT_LIVER_SPINBASE = REPO_ROOT / "data/spinbase/spinbase_hmdb_liver_tissue_1h.json"
DEFAULT_GLOBAL_SPINBASE = REPO_ROOT / "data/spinbase/spinbase_1h.json"
DEFAULT_BASELINE_LIBRARY = DATA_ROOT / "derived/liver/liver_baseline_library.h5"
DEFAULT_WATER_LIBRARY = DATA_ROOT / "derived/liver/liver_water_library.h5"
DEFAULT_RESIDUAL_TEXTURE_LIBRARY = DATA_ROOT / "derived/liver/liver_residual_texture_library.h5"
DEFAULT_OUTPUT = DATA_ROOT / "outputs/liver_simulated_spinforge.h5"
DEFAULT_LIVER_POINTS = 65536


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(out):
        return default
    return out


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def read_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return expand_data_paths(data) if isinstance(data, dict) else {}


def merge_config(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge a small experiment overlay into the base config."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def sample_interval(rng: np.random.Generator, values: Any, default: tuple[float, float]) -> float:
    try:
        low, high = (float(value) for value in values)
    except (TypeError, ValueError):
        low, high = default
    low, high = sorted((low, high))
    return float(rng.uniform(low, high)) if high > low else low


def load_spinbase(primary: Path, artifact: Path | None) -> dict[str, Any]:
    data = read_spinbase(str(primary))
    if artifact and artifact.is_file():
        data = merge_spinbases(data, read_spinbase(str(artifact)))
    return data


def metabolite_lookup(spinbase: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("hmdb_id") or "").strip().upper(): item
        for item in spinbase.get("metabolites", []) or []
        if str(item.get("hmdb_id") or "").strip()
    }


def standard_lookup(spinbase: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("alias") or "").strip().lower(): item
        for item in spinbase.get("standards", []) or []
        if str(item.get("alias") or "").strip()
    }


def read_panel(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sample_panel_metabolites(
    rows: list[dict[str, str]],
    rng: np.random.Generator,
    target_concentration_scale: float = 1.0,
    known_nuisance_concentration_scale: float = 1.0,
    known_nuisance_presence_scale: float = 1.0,
    known_nuisance_max: int | None = None,
) -> list[dict[str, Any]]:
    sampled: list[dict[str, Any]] = []
    known_nuisance: list[dict[str, Any]] = []
    for row in rows:
        hmdb_id = str(row.get("hmdb_id") or "").strip().upper()
        if not hmdb_id:
            continue
        component_role = str(row.get("component_role") or "target").strip()
        prob = _safe_float(row.get("presence_prob"), 1.0)
        prob = min(max(float(prob or 0.0), 0.0), 1.0)
        if component_role == "known_nuisance":
            prob = min(prob * max(float(known_nuisance_presence_scale), 0.0), 1.0)
        if rng.random() >= prob:
            continue
        c_min = _safe_float(row.get("min_μM"), None)
        c_max = _safe_float(row.get("max_μM"), None)
        if c_min is None and c_max is None:
            concentration = 1.0
        elif c_min is None:
            concentration = max(float(c_max), 0.0)
        elif c_max is None:
            concentration = max(float(c_min), 0.0)
        else:
            lo, hi = sorted((max(float(c_min), 0.0), max(float(c_max), 0.0)))
            distribution = str(row.get("concentration_distribution") or "uniform").strip().lower()
            if distribution == "log_uniform" and lo > 0.0 and hi > lo:
                concentration = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            else:
                concentration = float(rng.uniform(lo, hi)) if hi > lo else lo
        concentration *= float(
            known_nuisance_concentration_scale
            if component_role == "known_nuisance"
            else target_concentration_scale
        )
        item = {
            "hmdb_id": hmdb_id,
            "name": str(row.get("name") or "").strip(),
            "concentration": concentration,
            "panel": str(row.get("panel") or "").strip(),
            "presence_prob": prob,
            "min_uM": c_min,
            "max_uM": c_max,
            "value_source": str(row.get("value_source") or "").strip(),
            "component_role": component_role,
            "supervision": str(row.get("supervision") or "target").strip(),
            "evidence_tier": str(row.get("evidence_tier") or "").strip(),
            "concentration_distribution": str(row.get("concentration_distribution") or "uniform").strip(),
        }
        if item["component_role"] == "known_nuisance":
            known_nuisance.append(item)
        else:
            sampled.append(item)

    if known_nuisance_max is not None and known_nuisance_max >= 0 and len(known_nuisance) > known_nuisance_max:
        chosen = rng.choice(len(known_nuisance), size=known_nuisance_max, replace=False)
        sampled.extend(known_nuisance[int(index)] for index in chosen)
    else:
        sampled.extend(known_nuisance)
    return sampled


def choose_phase_profile(config: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    draw = float(rng.random())
    very = float(config.get("phase_distortion_very_mild_spectrum_prob", 0.0))
    mild = float(config.get("phase_distortion_mild_spectrum_prob", 0.0))
    normal = float(config.get("phase_distortion_normal_spectrum_prob", 0.0))
    strong = float(config.get("phase_distortion_strong_spectrum_prob", 0.0))

    if draw < strong:
        tier = "strong"
    elif draw < strong + normal:
        tier = "normal"
    elif draw < strong + normal + mild:
        tier = "mild"
    elif draw < strong + normal + mild + very:
        tier = "very_mild"
    elif rng.random() < float(config.get("phase_distortion_spectrum_prob", 0.0)):
        tier = "legacy"
    else:
        tier = "none"

    if tier == "none":
        return {
            "tier": tier,
            "partial_phase_chance": 0.0,
            "max_phase_degs": 0.0,
            "signal_phase_chance": 0.0,
            "signal_phase0_range": (0.0, 0.0),
            "signal_phase1_range": (0.0, 0.0),
            "global_phase0_range": (0.0, 0.0),
            "global_phase1_range": (0.0, 0.0),
        }
    if tier == "legacy":
        prefix = ""
    else:
        prefix = f"{tier}_"
    return {
        "tier": tier,
        "partial_phase_chance": float(config.get(f"{prefix}partial_phase_chance", config.get("partial_phase_chance", 0.0))),
        "max_phase_degs": float(config.get(f"{prefix}max_phase_degs", config.get("max_phase_degs", 0.0))),
        "signal_phase_chance": float(config.get(f"{prefix}signal_phase_chance", config.get("signal_phase_chance", 0.0))),
        "signal_phase0_range": tuple(config.get(f"{prefix}signal_phase0_range", config.get("signal_phase0_range", [0.0, 0.0]))),
        "signal_phase1_range": tuple(config.get(f"{prefix}signal_phase1_range", config.get("signal_phase1_range", [0.0, 0.0]))),
        "global_phase0_range": tuple(config.get(f"{prefix}global_phase0_range", config.get("global_phase0_range", [0.0, 0.0]))),
        "global_phase1_range": tuple(config.get(f"{prefix}global_phase1_range", config.get("global_phase1_range", [0.0, 0.0]))),
    }


def choose_liver_domain_profile(
    config: dict[str, Any],
    rng: np.random.Generator,
    requested_profile: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return per-spectrum liver-domain settings without changing baseline mode.

    ``baseline`` is deliberately an exact pass-through to the pre-t002
    generator.  ``expanded`` retains that distribution for part of the
    dataset and adds two restrained, token-richer variants.  The variants are
    nuisance/residual augmentation only; target metabolite labels and their
    concentration priors remain unchanged.
    """
    if requested_profile == "baseline":
        return dict(config), {"requested": "baseline", "selected": "baseline", "overrides": {}}

    if requested_profile in {"universal_v2", "universal_v2_calibrated"}:
        spectrum_config = dict(config)
        shift_regimes = config.get("liver_shift_regimes", [])
        if not isinstance(shift_regimes, list) or not shift_regimes:
            raise ValueError("universal_v2 requires a non-empty liver_shift_regimes list.")
        valid_shift_regimes = [item for item in shift_regimes if isinstance(item, dict)]
        if not valid_shift_regimes:
            raise ValueError("liver_shift_regimes must contain mapping entries.")
        weights = np.asarray([max(float(item.get("probability", 0.0)), 0.0) for item in valid_shift_regimes])
        if not np.isfinite(weights).all() or float(weights.sum()) <= 0.0:
            raise ValueError("liver_shift_regimes probabilities must contain a positive finite total.")
        weights /= float(weights.sum())
        shift_regime = valid_shift_regimes[int(rng.choice(len(valid_shift_regimes), p=weights))]
        global_shift_range = shift_regime.get("global_shift_range", [0.0, 0.0])
        if not isinstance(global_shift_range, (list, tuple)) or len(global_shift_range) != 2:
            raise ValueError("Each liver_shift_regimes entry needs global_shift_range: [min_ppm, max_ppm].")
        global_shift = sample_interval(rng, global_shift_range, (0.0, 0.0))
        calibrated_profile: dict[str, Any] | None = None
        selected_profile = requested_profile
        if requested_profile == "universal_v2_calibrated":
            raw_profiles = config.get("liver_v21_calibration_profiles", [])
            profiles = [item for item in raw_profiles if isinstance(item, dict)]
            if not profiles:
                raise ValueError(
                    "universal_v2_calibrated requires liver_v21_calibration_profiles entries."
                )
            profile_weights = np.asarray(
                [max(float(item.get("probability", 0.0)), 0.0) for item in profiles],
                dtype=float,
            )
            if not np.isfinite(profile_weights).all() or float(profile_weights.sum()) <= 0.0:
                raise ValueError("liver_v21_calibration_profiles need a positive finite probability total.")
            profile_weights /= float(profile_weights.sum())
            calibrated_profile = profiles[int(rng.choice(len(profiles), p=profile_weights))]
            selected_profile = str(calibrated_profile.get("name", "calibrated"))

        profile_source = calibrated_profile or config
        unknown_family_range = [
            int(value)
            for value in profile_source.get(
                "unknown_nuisance_family_range",
                config.get(
                    "liver_universal_unknown_nuisance_family_range",
                    [int(config.get("liver_unknown_nuisance_families", 0))] * 2,
                ),
            )
        ]
        metabolite_scale_range = profile_source.get("metabolite_scale_multiplier_range", [0.35, 0.75])
        unknown_height_scale_range = profile_source.get("unknown_height_scale_range", [0.55, 1.20])
        known_nuisance_delta_range = [
            int(value) for value in profile_source.get("known_nuisance_max_delta_range", [-5, 5])
        ]
        overrides = {
            "liver_metabolite_scale_multiplier": sample_interval(
                rng, metabolite_scale_range, (0.35, 0.75)
            ),
            "liver_known_nuisance_max": max(
                0,
                int(config.get("liver_known_nuisance_max", 0))
                + int(rng.integers(min(known_nuisance_delta_range), max(known_nuisance_delta_range) + 1)),
            ),
            "liver_unknown_nuisance_families": max(
                0,
                int(rng.integers(min(unknown_family_range), max(unknown_family_range) + 1)),
            ),
            "liver_unknown_height_scale": float(config.get("liver_unknown_height_scale", 1.0))
            * sample_interval(rng, unknown_height_scale_range, (0.55, 1.20)),
            # All panel metabolites use the same regime.  The shared term
            # captures residual registration/matrix variation; lower-level
            # terms retain coherent multiplets while broadening ppm coverage.
            "liver_shift_regime": str(shift_regime.get("name", "unnamed")),
            "liver_global_metabolite_shift_ppm": float(global_shift),
            "liver_metabolite_shift_range": list(shift_regime.get("metabolite_shift_range", [0.0, 0.0])),
            "liver_signal_shift_range": list(shift_regime.get("signal_shift_range", [0.0, 0.0])),
            "liver_line_shift_range": list(shift_regime.get("line_shift_range", [0.0, 0.0])),
        }
        if calibrated_profile is not None:
            overrides["liver_unknown_height_distribution"] = str(
                calibrated_profile.get("unknown_height_distribution", "log_uniform")
            )
            mm_probabilities = calibrated_profile.get("macromolecule_profile_probabilities")
            if isinstance(mm_probabilities, dict):
                overrides["liver_macromolecule_profile_probabilities"] = dict(mm_probabilities)
        spectrum_config.update(overrides)
        return spectrum_config, {
            "requested": requested_profile,
            "selected": selected_profile,
            "overrides": overrides,
            "shift_regime": {
                "name": overrides["liver_shift_regime"],
                "global_shift_ppm": float(global_shift),
                "metabolite_shift_range": overrides["liver_metabolite_shift_range"],
                "signal_shift_range": overrides["liver_signal_shift_range"],
                "line_shift_range": overrides["liver_line_shift_range"],
            },
            "calibration_profile": calibrated_profile,
            "biological_scope": "liver_presat_cross_species",
            "species_conditioned": False,
        }

    if requested_profile not in {"expanded", "matched"}:
        raise ValueError(f"Unsupported liver domain profile: {requested_profile}")

    if requested_profile == "matched":
        # Keep a minority of the established T002 variants, but make most
        # spectra carry weak, post-arPLS empirical structure.  That structure
        # is deliberately unlabeled: it teaches the downstream model that a
        # substantial share of DeepPicker tokens is outside the known panel.
        draw = float(rng.random())
        spectrum_config = dict(config)
        if draw < 0.10:
            selected = "baseline"
            overrides: dict[str, Any] = {}
        elif draw < 0.25:
            selected = "texture_rich"
            overrides = {
                "liver_residual_texture_count": max(2, int(config.get("liver_residual_texture_count", 1))),
                "liver_residual_texture_gain": float(config.get("liver_residual_texture_gain", 0.7)) * 1.15,
                "liver_residual_texture_shift_range": [-0.015, 0.015],
                "liver_residual_texture_target_p95": max(
                    float(config.get("liver_residual_texture_target_p95", 0.0)), 0.012
                ),
                "liver_baseline_mix_prob": max(float(config.get("liver_baseline_mix_prob", 0.0)), 0.35),
                "liver_baseline_warp_strength": max(float(config.get("liver_baseline_warp_strength", 0.0)), 0.075),
                "liver_baseline_noise_sigma": max(float(config.get("liver_baseline_noise_sigma", 0.0)), 0.00015),
            }
        elif draw < 0.40:
            selected = "nuisance_rich"
            overrides = {
                "liver_known_nuisance_max": int(config.get("liver_known_nuisance_max", 0)) + 10,
                "liver_known_nuisance_concentration_scale": float(
                    config.get("liver_known_nuisance_concentration_scale", 1.0)
                ) * 1.25,
                "liver_residual_texture_count": max(2, int(config.get("liver_residual_texture_count", 1))),
                "liver_residual_texture_gain": float(config.get("liver_residual_texture_gain", 0.7)) * 1.10,
                "liver_residual_texture_shift_range": [-0.02, 0.02],
                "liver_residual_texture_target_p95": max(
                    float(config.get("liver_residual_texture_target_p95", 0.0)), 0.014
                ),
                "liver_unknown_nuisance_families": int(rng.integers(1, 3)),
                "liver_unknown_height_scale": float(rng.uniform(0.35, 0.65)),
                "liver_baseline_mix_prob": max(float(config.get("liver_baseline_mix_prob", 0.0)), 0.25),
            }
        else:
            selected = "experimental_like"
            overrides = {
                # Bring the labelled panel closer to the experimentally seen
                # TSP-relative amplitude distribution without changing its
                # concentration priors for the retained T002 variants.
                "liver_metabolite_scale_multiplier": float(rng.uniform(0.40, 0.65)),
                "liver_known_nuisance_max": int(config.get("liver_known_nuisance_max", 0)) + 25,
                "liver_known_nuisance_concentration_scale": float(
                    config.get("liver_known_nuisance_concentration_scale", 1.0)
                ) * float(rng.uniform(0.70, 1.00)),
                # These are real DeepPicker reconstructions from the 15 liver
                # presat spectra.  They are added after arPLS because their
                # source spectra had already undergone the same correction.
                "liver_residual_texture_stage": "post_arpls",
                "liver_residual_texture_count": int(rng.integers(2, 5)),
                "liver_residual_texture_gain": float(rng.uniform(0.75, 1.15)),
                "liver_residual_texture_shift_range": [-0.018, 0.018],
                "liver_residual_texture_target_p95": float(rng.uniform(0.0025, 0.0045)),
                "liver_unknown_nuisance_families": int(rng.integers(2, 5)),
                "liver_unknown_height_scale": float(rng.uniform(0.25, 0.55)),
                "liver_baseline_mix_prob": max(float(config.get("liver_baseline_mix_prob", 0.0)), 0.35),
                "liver_baseline_warp_strength": max(float(config.get("liver_baseline_warp_strength", 0.0)), 0.075),
                "liver_baseline_noise_sigma": max(float(config.get("liver_baseline_noise_sigma", 0.0)), 0.00015),
            }
        spectrum_config.update(overrides)
        return spectrum_config, {
            "requested": "matched",
            "selected": selected,
            "draw": draw,
            "overrides": overrides,
        }

    draw = float(rng.random())
    baseline_probability = float(config.get("liver_expanded_baseline_probability", 0.45))
    texture_probability = float(config.get("liver_expanded_texture_probability", 0.35))
    if baseline_probability < 0.0 or texture_probability < 0.0 or baseline_probability + texture_probability > 1.0:
        raise ValueError("Expanded liver-domain profile probabilities must be non-negative and sum to <= 1.")

    spectrum_config = dict(config)
    overrides: dict[str, Any] = {}
    if draw < baseline_probability:
        selected = "baseline"
    elif draw < baseline_probability + texture_probability:
        selected = "texture_rich"
        overrides = {
            "liver_residual_texture_count": max(2, int(config.get("liver_residual_texture_count", 1))),
            "liver_residual_texture_gain": float(config.get("liver_residual_texture_gain", 0.7)) * 1.15,
            "liver_residual_texture_shift_range": [-0.015, 0.015],
            "liver_residual_texture_target_p95": max(
                float(config.get("liver_residual_texture_target_p95", 0.0)), 0.012
            ),
            "liver_baseline_mix_prob": max(float(config.get("liver_baseline_mix_prob", 0.0)), 0.35),
            "liver_baseline_warp_strength": max(float(config.get("liver_baseline_warp_strength", 0.0)), 0.075),
            "liver_baseline_noise_sigma": max(float(config.get("liver_baseline_noise_sigma", 0.0)), 0.00015),
        }
    else:
        selected = "nuisance_rich"
        overrides = {
            "liver_known_nuisance_max": int(config.get("liver_known_nuisance_max", 0)) + 10,
            "liver_known_nuisance_concentration_scale": float(
                config.get("liver_known_nuisance_concentration_scale", 1.0)
            ) * 1.25,
            "liver_residual_texture_count": max(2, int(config.get("liver_residual_texture_count", 1))),
            "liver_residual_texture_gain": float(config.get("liver_residual_texture_gain", 0.7)) * 1.10,
            "liver_residual_texture_shift_range": [-0.02, 0.02],
            "liver_residual_texture_target_p95": max(
                float(config.get("liver_residual_texture_target_p95", 0.0)), 0.014
            ),
            "liver_unknown_nuisance_families": int(rng.integers(1, 3)),
            "liver_unknown_height_scale": float(rng.uniform(0.35, 0.65)),
            "liver_baseline_mix_prob": max(float(config.get("liver_baseline_mix_prob", 0.0)), 0.25),
        }

    spectrum_config.update(overrides)
    return spectrum_config, {
        "requested": "expanded",
        "selected": selected,
        "draw": draw,
        "overrides": overrides,
    }


def signal_amplitudes(signal: dict[str, Any], concentration: float, concentration_mode: str) -> list[float]:
    heights = [float(x) for x in signal.get("heights") or [1.0]]
    base_intensity = float(_safe_float(signal.get("intensity"), 1.0) or 1.0)
    concentration = max(float(concentration), 0.0)
    if concentration_mode == "integral":
        sum_heights = float(sum(heights)) or 1.0
        n_h = _safe_float(signal.get("nH"), None)
        target_integral = concentration * (float(n_h) if n_h and n_h > 0 else base_intensity * sum_heights)
        return [float(h) * target_integral / sum_heights for h in heights]
    return [float(h) * concentration * base_intensity for h in heights]


def phase_curve(
    curve: np.ndarray,
    ppm: np.ndarray,
    phase0_deg: float,
    phase1_deg: float = 0.0,
    pivot_ppm: float | None = None,
) -> np.ndarray:
    if abs(float(phase0_deg)) < 1e-15 and abs(float(phase1_deg)) < 1e-15:
        return curve
    if abs(float(phase1_deg)) < 1e-15:
        return curve * float(np.cos(np.deg2rad(float(phase0_deg))))
    return apply_phase_distortion(curve, ppm, float(phase0_deg), float(phase1_deg), pivot_ppm)


def add_signal_components(
    *,
    ppm: np.ndarray,
    item: dict[str, Any],
    metabolite: dict[str, Any],
    rng: np.random.Generator,
    config: dict[str, Any],
    phase: dict[str, Any],
    phase_pivot_ppm: float | None,
    is_standard: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    concentration = float(item["concentration"])
    concentration_mode = str(config.get("concentration_mode", "integral")).strip().lower()
    gamma_range = tuple(config.get("gamma_range", [0.00018, 0.00034]))
    sigma_range = tuple(config.get("sigma_range", [0.00128, 0.00155]))
    shift_random = float(config.get("shift_random", 0.0))
    hierarchical_shift = bool(config.get("liver_hierarchical_shift_enabled", False)) and not is_standard
    global_metabolite_shift = (
        float(config.get("liver_global_metabolite_shift_ppm", 0.0)) if hierarchical_shift else 0.0
    )
    shift_overrides = config.get("liver_shift_overrides", {})
    shift_override = shift_overrides.get(str(item["hmdb_id"]).upper(), {}) if isinstance(shift_overrides, dict) else {}
    if hierarchical_shift:
        metabolite_shift_range = shift_override.get(
            "metabolite_shift_range",
            config.get("liver_metabolite_shift_range", [0.0, 0.0]),
        )
        signal_shift_range = shift_override.get(
            "signal_shift_range",
            config.get("liver_signal_shift_range", [-shift_random, shift_random]),
        )
        intra_range = tuple(
            shift_override.get(
                "line_shift_range",
                config.get("liver_line_shift_range", config.get("intra_signal_shift_range", [0.0, 0.0])),
            )
        )
        metabolite_shift = sample_interval(rng, metabolite_shift_range, (0.0, 0.0))
    else:
        signal_shift_range = [-shift_random, shift_random]
        intra_range = tuple(config.get("intra_signal_shift_range", [0.0, 0.0]))
        metabolite_shift = 0.0
    signal_sum = np.zeros_like(ppm)
    components: list[dict[str, Any]] = []
    hmdb_id = str(item["hmdb_id"])
    name = str(item.get("name") or metabolite.get("name") or hmdb_id)

    for signal_index, signal in enumerate(metabolite.get("signals", []) or []):
        raw_positions = [float(x) for x in signal.get("positions") or [signal.get("center", 0.0)]]
        amplitudes = signal_amplitudes(signal, concentration, concentration_mode)
        if len(amplitudes) < len(raw_positions):
            amplitudes.extend([amplitudes[-1] if amplitudes else 0.0] * (len(raw_positions) - len(amplitudes)))
        gamma = float(rng.uniform(*gamma_range))
        sigma = float(rng.uniform(*sigma_range))
        signal_shift = sample_interval(rng, signal_shift_range, (-shift_random, shift_random))
        if len(raw_positions) > 1 and abs(float(intra_range[1]) - float(intra_range[0])) > 0:
            sub_shifts = [float(rng.uniform(*intra_range)) for _ in raw_positions]
        else:
            sub_shifts = [0.0 for _ in raw_positions]

        signal_phase_applied = bool(rng.random() < float(phase["signal_phase_chance"]))
        signal_phase0 = float(rng.uniform(*phase["signal_phase0_range"])) if signal_phase_applied else 0.0
        signal_phase1 = float(rng.uniform(*phase["signal_phase1_range"])) if signal_phase_applied else 0.0

        for peak_index, (position, amplitude, local_shift) in enumerate(zip(raw_positions, amplitudes, sub_shifts)):
            center = float(position) + global_metabolite_shift + metabolite_shift + signal_shift + float(local_shift)
            curve = voigt_profile(ppm, center, float(amplitude), gamma, sigma)
            subpeak_phase0 = 0.0
            if rng.random() < float(phase["partial_phase_chance"]):
                subpeak_phase0 = float(rng.uniform(-float(phase["max_phase_degs"]), float(phase["max_phase_degs"])))
                curve = phase_curve(curve, ppm, subpeak_phase0)
            curve = apply_phase_distortion(curve, ppm, signal_phase0, signal_phase1, phase_pivot_ppm)
            signal_sum += curve
            components.append(
                {
                    "hmdb_id": hmdb_id,
                    "name": name,
                    "standard": bool(is_standard),
                    "panel": item.get("panel"),
                    "component_role": "standard" if is_standard else item.get("component_role", "target"),
                    "supervision": "reference" if is_standard else item.get("supervision", "target"),
                    "evidence_tier": "reference_standard" if is_standard else item.get("evidence_tier"),
                    "concentration": float(concentration),
                    "signal_index": int(signal_index),
                    "peak_index": int(peak_index),
                    "position_ppm": float(center),
                    "spinbase_position_ppm": float(position),
                    "global_metabolite_shift_ppm": float(global_metabolite_shift),
                    "metabolite_shift_ppm": float(metabolite_shift),
                    "signal_shift_ppm": float(signal_shift),
                    "line_shift_ppm": float(local_shift),
                    "amplitude": float(amplitude),
                    "gamma": float(gamma),
                    "sigma": float(sigma),
                    "subpeak_phase0_deg": float(subpeak_phase0),
                    "signal_phase0_deg": float(signal_phase0),
                    "signal_phase1_deg": float(signal_phase1),
                    "phase_pivot_ppm": float(phase_pivot_ppm) if phase_pivot_ppm is not None else None,
                    "curve_y_max": float(np.max(curve)) if curve.size else 0.0,
                    "curve_abs_max": float(np.max(np.abs(curve))) if curve.size else 0.0,
                }
            )
    return signal_sum, components


def add_noise(spectrum: np.ndarray, config: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    max_signal = float(np.max(np.abs(spectrum))) if spectrum.size else 1.0
    if max_signal < 1e-12:
        max_signal = 1.0
    noise = rng.normal(0.0, float(config.get("noise_level", 0.0)) * max_signal, spectrum.size)
    colored_strength = float(config.get("noise_colored_strength", 0.0))
    if colored_strength > 0:
        win = int(config.get("noise_colored_window", 31))
        if win < 3:
            win = 3
        if win % 2 == 0:
            win += 1
        kernel = np.ones(win, dtype=float) / float(win)
        colored = np.convolve(noise, kernel, mode="same")
        cstd = float(np.std(colored))
        if cstd > 0:
            colored *= float(np.std(noise)) / cstd
        noise = (1.0 - colored_strength) * noise + colored_strength * colored
    return spectrum + noise


def add_water_and_baseline(
    *,
    ppm: np.ndarray,
    intensity: np.ndarray,
    rng: np.random.Generator,
    water_entries: list[dict[str, Any]],
    baseline_entries: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    water_metadata: dict[str, Any] = {"enabled": bool(water_entries)}
    baseline_metadata: dict[str, Any] = {"enabled": bool(baseline_entries), "baseline_corrected": False}

    if water_entries:
        water_entry = water_entries[int(rng.integers(len(water_entries)))]
        water = resample_baseline(water_entry["ppm"], water_entry["water"], ppm)
        water_gain = float(config.get("liver_water_gain", config.get("water_gain", 1.0)))
        water = water * water_gain
        intensity = intensity + water
        water_metadata.update(
            {
                "water_id": water_entry.get("id"),
                "water_gain": float(water_gain),
                "water_selection_mode": "random",
                "water_min": float(np.nanmin(water)),
                "water_max": float(np.nanmax(water)),
            }
        )
        entry_meta = water_entry.get("metadata")
        if isinstance(entry_meta, dict):
            water_metadata.update(entry_meta)

    if baseline_entries:
        base_entry = baseline_entries[int(rng.integers(len(baseline_entries)))]
        baseline = resample_baseline(base_entry["ppm"], base_entry["baseline"], ppm)
        baseline_ids = [base_entry.get("id")]

        mix_prob = float(config.get("liver_baseline_mix_prob", config.get("baseline_mix_prob", 0.0)))
        if mix_prob > 0 and len(baseline_entries) > 1 and rng.random() < mix_prob:
            alt_entry = baseline_entries[int(rng.integers(len(baseline_entries)))]
            if alt_entry.get("id") != base_entry.get("id"):
                alt = resample_baseline(alt_entry["ppm"], alt_entry["baseline"], ppm)
                alpha_range = config.get("baseline_mix_alpha_range", [0.3, 0.7])
                alpha = float(rng.uniform(float(alpha_range[0]), float(alpha_range[1])))
                baseline = alpha * baseline + (1.0 - alpha) * alt
                baseline_ids.append(alt_entry.get("id"))
                baseline_metadata["baseline_mix_alpha"] = float(alpha)

        scale_range = config.get("liver_baseline_scale_range", config.get("baseline_scale_range", [0.8, 1.2]))
        baseline, augment_meta = augment_baseline(
            ppm,
            baseline,
            rng,
            scale_range=(float(scale_range[0]), float(scale_range[1])),
            warp_strength=float(config.get("liver_baseline_warp_strength", config.get("baseline_warp_strength", 0.05))),
            warp_knots=int(config.get("liver_baseline_warp_knots", config.get("baseline_warp_knots", 8))),
            noise_sigma=float(config.get("liver_baseline_noise_sigma", config.get("baseline_noise_sigma", 0.0))),
            offset_prob=float(config.get("liver_baseline_offset_prob", config.get("baseline_offset_prob", 0.0))),
            offset_range=tuple(config.get("liver_baseline_offset_range", config.get("baseline_offset_range", [0.0, 0.0]))),
        )
        baseline_gain = float(config.get("liver_baseline_gain", config.get("baseline_gain", 1.0)))
        baseline = baseline * baseline_gain
        intensity = intensity + baseline
        baseline_metadata.update(augment_meta)
        baseline_metadata.update(
            {
                "baseline_ids": baseline_ids,
                "baseline_gain": float(baseline_gain),
                "baseline_min": float(np.nanmin(baseline)),
                "baseline_max": float(np.nanmax(baseline)),
            }
        )
        entry_meta = base_entry.get("metadata")
        if isinstance(entry_meta, dict):
            baseline_metadata["source_metadata"] = entry_meta

    return intensity, water_metadata, baseline_metadata


def apply_reference_scaling(
    *,
    ppm: np.ndarray,
    intensity: np.ndarray,
    components: list[dict[str, Any]],
    config: dict[str, Any],
    spinbase_path: Path,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    mode = str(config.get("reference_scale_mode", "height")).strip().lower()
    if mode == "none":
        return ppm, intensity, 0.0, 1.0
    if mode == "integral":
        ppm2, intensity2, ref_shift, scale_factor = scale_spectrum_by_reference_integral(
            spinbase_json_path=str(spinbase_path),
            ppm_array=ppm,
            intensity_array=intensity,
            reference_alias=str(config.get("standard_alias", "TSP-d4")),
            window=float(config.get("reference_window", 0.2)),
            target_ppm=float(config.get("reference_target_ppm", 0.0)),
            target_concentration=config.get("reference_target_concentration"),
            target_integral=config.get("reference_target_integral"),
        )
    else:
        ppm2, intensity2, ref_shift, scale_factor = scale_spectrum_by_reference(
            spinbase_json_path=str(spinbase_path),
            ppm_array=ppm,
            intensity_array=intensity,
            reference_alias=str(config.get("standard_alias", "TSP-d4")),
            window=float(config.get("reference_window", 0.2)),
            target_ppm=float(config.get("reference_target_ppm", 0.0)),
            target_amp=float(config.get("reference_target_amp", 1.0)),
        )
    for comp in components:
        comp["position_ppm"] = float(comp["position_ppm"]) - float(ref_shift)
        comp["amplitude"] = float(comp["amplitude"]) * float(scale_factor)
        comp["curve_y_max"] = float(comp["curve_y_max"]) * float(scale_factor)
        comp["curve_abs_max"] = float(comp["curve_abs_max"]) * float(scale_factor)
        if comp.get("phase_pivot_ppm") is not None:
            comp["phase_pivot_ppm"] = float(comp["phase_pivot_ppm"]) - float(ref_shift)
    return ppm2, intensity2, float(ref_shift), float(scale_factor)


def scale_components(components: list[dict[str, Any]], scale_factor: float) -> None:
    for comp in components:
        comp["amplitude"] = float(comp["amplitude"]) * float(scale_factor)
        comp["curve_y_max"] = float(comp["curve_y_max"]) * float(scale_factor)
        comp["curve_abs_max"] = float(comp["curve_abs_max"]) * float(scale_factor)
        if comp.get("target_height") is not None:
            comp["target_height"] = float(comp["target_height"]) * float(scale_factor)


def scale_to_reference_window(
    ppm: np.ndarray,
    intensity: np.ndarray,
    target_ppm: float,
    target_amp: float,
    window: float,
) -> tuple[np.ndarray, float]:
    low = float(target_ppm) - float(window)
    high = float(target_ppm) + float(window)
    mask = (ppm >= low) & (ppm <= high)
    if not np.any(mask):
        return intensity, 1.0
    peak = float(np.nanmax(np.abs(intensity[mask])))
    if peak <= 0 or not np.isfinite(peak):
        return intensity, 1.0
    scale_factor = float(target_amp) / peak
    return intensity * scale_factor, scale_factor


def add_unknown_nuisance_families(
    ppm: np.ndarray,
    rng: np.random.Generator,
    config: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]], int]:
    """Add weak, unlabeled resonance families for chemistry missing from SpinBase.

    These are deliberately not metabolite labels.  They represent unresolved
    liver chemistry and unlisted compounds so DeepPicker sees realistic weak
    tokens without teaching the classifier a false named target.
    """
    requested = int(config.get("liver_unknown_nuisance_families", 0))
    if requested <= 0:
        return np.zeros_like(ppm), [], 0

    ppm_low = float(np.min(ppm))
    ppm_high = float(np.max(ppm))
    avoid_low, avoid_high = (float(value) for value in config.get("liver_unknown_avoid_tsp_ppm", [-0.2, 0.2]))
    family_size_range = tuple(int(value) for value in config.get("liver_unknown_family_size_range", [1, 4]))
    unknown_height_scale = float(config.get("liver_unknown_height_scale", 1.0))
    height_range = tuple(
        float(value) * unknown_height_scale
        for value in config.get("liver_unknown_height_range", [0.0003, 0.008])
    )
    gamma_range = tuple(float(value) for value in config.get("liver_unknown_gamma_range", [0.00018, 0.0008]))
    sigma_range = tuple(float(value) for value in config.get("liver_unknown_sigma_range", [0.0005, 0.0025]))
    spacing_range = tuple(float(value) for value in config.get("liver_unknown_spacing_range", [0.001, 0.012]))
    raw_regions = config.get("liver_unknown_ppm_regions", [])
    regions: list[tuple[float, float, float]] = []
    if isinstance(raw_regions, list):
        for raw_region in raw_regions:
            if not isinstance(raw_region, dict):
                continue
            low = max(ppm_low + 0.05, float(raw_region.get("ppm_min", ppm_low)))
            high = min(ppm_high - 0.05, float(raw_region.get("ppm_max", ppm_high)))
            weight = max(float(raw_region.get("weight", 0.0)), 0.0)
            if high > low and weight > 0.0:
                regions.append((low, high, weight))
    region_weights = np.asarray([region[2] for region in regions], dtype=float)
    if region_weights.size:
        region_weights /= float(np.sum(region_weights))

    nuisance = np.zeros_like(ppm)
    components: list[dict[str, Any]] = []
    for family_id in range(requested):
        for _ in range(100):
            if regions:
                region_index = int(rng.choice(len(regions), p=region_weights))
                region_low, region_high, _weight = regions[region_index]
                center = float(rng.uniform(region_low, region_high))
            else:
                center = float(rng.uniform(ppm_low + 0.05, ppm_high - 0.05))
            if not (avoid_low <= center <= avoid_high):
                break
        family_size = int(rng.integers(min(family_size_range), max(family_size_range) + 1))
        base_gamma = float(rng.uniform(*gamma_range))
        base_sigma = float(rng.uniform(*sigma_range))
        for peak_index in range(family_size):
            if peak_index == 0:
                position = center
            else:
                position = center + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(*spacing_range))
            if position <= ppm_low or position >= ppm_high or avoid_low <= position <= avoid_high:
                continue
            gamma = max(base_gamma * float(rng.uniform(0.8, 1.2)), np.finfo(float).eps)
            sigma = max(base_sigma * float(rng.uniform(0.8, 1.2)), np.finfo(float).eps)
            height_distribution = str(config.get("liver_unknown_height_distribution", "uniform")).strip().lower()
            if height_distribution == "log_uniform" and min(height_range) > 0.0:
                desired_height = float(np.exp(rng.uniform(np.log(min(height_range)), np.log(max(height_range)))))
            elif height_distribution == "uniform":
                desired_height = float(rng.uniform(*height_range))
            else:
                raise ValueError(f"Unsupported liver_unknown_height_distribution: {height_distribution}")
            unit_height = float(voigt_profile(np.asarray([position]), position, 1.0, gamma, sigma)[0])
            amplitude = desired_height / max(abs(unit_height), np.finfo(float).eps)
            curve = voigt_profile(ppm, position, amplitude, gamma, sigma)
            nuisance += curve
            components.append(
                {
                    "hmdb_id": None,
                    "name": f"Unknown nuisance family {family_id + 1}",
                    "standard": False,
                    "panel": "unknown_nuisance",
                    "component_role": "unknown_nuisance",
                    "supervision": "unknown",
                    "evidence_tier": "missing_peaklist_proxy",
                    "family_id": int(family_id),
                    "concentration": None,
                    "signal_index": 0,
                    "peak_index": int(peak_index),
                    "position_ppm": float(position),
                    "amplitude": float(amplitude),
                    "gamma": float(gamma),
                    "sigma": float(sigma),
                    "subpeak_phase0_deg": 0.0,
                    "signal_phase0_deg": 0.0,
                    "signal_phase1_deg": 0.0,
                    "phase_pivot_ppm": None,
                    "curve_y_max": float(np.max(curve)) if curve.size else 0.0,
                    "curve_abs_max": float(np.max(np.abs(curve))) if curve.size else 0.0,
                }
            )
    return nuisance, components, requested


def _voigt_with_target_height(
    ppm: np.ndarray,
    position: float,
    target_height: float,
    gamma: float,
    sigma: float,
) -> tuple[np.ndarray, float]:
    unit_height = float(voigt_profile(np.asarray([position]), position, 1.0, gamma, sigma)[0])
    amplitude = float(target_height) / max(abs(unit_height), np.finfo(float).eps)
    return voigt_profile(ppm, position, amplitude, gamma, sigma), amplitude


def _smooth_random_texture(
    size: int,
    rng: np.random.Generator,
    sigma_points: float,
) -> np.ndarray:
    radius = max(2, int(np.ceil(5.0 * sigma_points)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * np.square(x / max(sigma_points, np.finfo(float).eps)))
    kernel /= float(np.sum(kernel))
    return np.convolve(rng.normal(0.0, 1.0, size), kernel, mode="same")


def choose_macromolecule_profile(config: dict[str, Any], rng: np.random.Generator) -> tuple[str, float]:
    probabilities = config.get(
        "liver_macromolecule_profile_probabilities",
        {"trace": 0.10, "low": 0.25, "medium": 0.50, "high": 0.15},
    )
    height_ranges = config.get(
        "liver_macromolecule_height_ranges",
        {
            "trace": [0.0005, 0.0020],
            "low": [0.0020, 0.0080],
            "medium": [0.0060, 0.0250],
            "high": [0.0180, 0.0600],
        },
    )
    names = [str(name) for name in probabilities]
    weights = np.asarray([max(float(probabilities[name]), 0.0) for name in names], dtype=float)
    if not names or float(np.sum(weights)) <= 0.0:
        return "none", 0.0
    weights /= float(np.sum(weights))
    profile = str(rng.choice(names, p=weights))
    return profile, sample_interval(rng, height_ranges.get(profile, [0.0, 0.0]), (0.0, 0.0))


def add_macromolecular_background(
    ppm: np.ndarray,
    rng: np.random.Generator,
    config: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Generate correlated MM/lipid envelopes before the final arPLS step.

    Components are chemically anchored but deliberately carry no metabolite
    label.  They model broad macromolecular/lipid structure that DeepPicker
    may tile with several fitted Voigts in experimental liver spectra.
    """
    enabled = bool(config.get("liver_macromolecules_enabled", False))
    metadata: dict[str, Any] = {
        "enabled": enabled,
        "component_role": "macromolecular_background",
        "training_label": "ignore",
        "species_conditioned": False,
    }
    if not enabled:
        return np.zeros_like(ppm), [], metadata

    profile, profile_height = choose_macromolecule_profile(config, rng)
    bands = config.get("liver_macromolecule_bands", [])
    if profile_height <= 0.0 or not isinstance(bands, list):
        metadata.update({"profile": profile, "profile_height": profile_height, "component_count": 0})
        return np.zeros_like(ppm), [], metadata

    global_gain = sample_interval(
        rng,
        config.get("liver_macromolecule_global_gain_range", [0.85, 1.15]),
        (0.85, 1.15),
    )
    shared_shift = sample_interval(
        rng,
        config.get("liver_macromolecule_shared_shift_range", [-0.006, 0.006]),
        (-0.006, 0.006),
    )
    background = np.zeros_like(ppm)
    components: list[dict[str, Any]] = []
    active_bands: list[dict[str, Any]] = []
    ppm_low, ppm_high = float(np.min(ppm)), float(np.max(ppm))
    fine_count_multipliers = config.get(
        "liver_macromolecule_fine_count_multipliers",
        {"trace": 0.75, "low": 1.25, "medium": 2.0, "high": 3.0},
    )
    fine_count_multiplier = max(float(fine_count_multipliers.get(profile, 1.0)), 0.0)

    for band_index, raw_band in enumerate(bands):
        if not isinstance(raw_band, dict):
            continue
        presence_prob = min(max(float(raw_band.get("presence_prob", 1.0)), 0.0), 1.0)
        if rng.random() >= presence_prob:
            continue
        center = float(raw_band.get("center_ppm", 0.0)) + shared_shift + sample_interval(
            rng,
            raw_band.get("center_jitter_range", [-0.012, 0.012]),
            (-0.012, 0.012),
        )
        if center <= ppm_low or center >= ppm_high:
            continue
        band_gain = sample_interval(rng, raw_band.get("relative_height_range", [0.5, 1.0]), (0.5, 1.0))
        target_height = profile_height * global_gain * band_gain
        broad_count_range = [int(value) for value in raw_band.get("broad_count_range", [2, 4])]
        broad_count = int(rng.integers(min(broad_count_range), max(broad_count_range) + 1))
        broad_weights = rng.uniform(0.65, 1.35, size=broad_count)
        broad_weights /= max(float(np.sum(broad_weights)), np.finfo(float).eps)
        band_component_start = len(components)

        for component_index in range(broad_count):
            position = center + sample_interval(
                rng,
                raw_band.get("broad_offset_range", [-0.04, 0.04]),
                (-0.04, 0.04),
            )
            gamma = max(
                sample_interval(
                    rng,
                    raw_band.get(
                        "broad_gamma_range",
                        config.get("liver_macromolecule_broad_gamma_range", [0.010, 0.045]),
                    ),
                    (0.010, 0.045),
                ),
                np.finfo(float).eps,
            )
            sigma = max(
                sample_interval(
                    rng,
                    raw_band.get(
                        "broad_sigma_range",
                        config.get("liver_macromolecule_broad_sigma_range", [0.012, 0.060]),
                    ),
                    (0.012, 0.060),
                ),
                np.finfo(float).eps,
            )
            desired_height = target_height * float(broad_weights[component_index])
            curve, amplitude = _voigt_with_target_height(ppm, position, desired_height, gamma, sigma)
            background += curve
            components.append(
                {
                    "band_id": int(band_index),
                    "band_name": str(raw_band.get("name", f"MM band {band_index + 1}")),
                    "component_type": "broad_envelope",
                    "component_role": "macromolecular_background",
                    "supervision": "ignore",
                    "position_ppm": float(position),
                    "amplitude": float(amplitude),
                    "target_height": float(desired_height),
                    "gamma": float(gamma),
                    "sigma": float(sigma),
                    "curve_y_max": float(np.max(curve)),
                    "curve_abs_max": float(np.max(np.abs(curve))),
                }
            )

        fine_count_range = [int(value) for value in raw_band.get("fine_count_range", [1, 4])]
        sampled_fine_count = int(rng.integers(min(fine_count_range), max(fine_count_range) + 1))
        fine_count = max(0, int(round(sampled_fine_count * fine_count_multiplier)))
        fine_fraction_range = raw_band.get(
            "fine_height_fraction_range",
            config.get("liver_macromolecule_fine_height_fraction_range", [0.04, 0.16]),
        )
        for component_index in range(fine_count):
            position = center + sample_interval(
                rng,
                raw_band.get(
                    "fine_offset_range",
                    config.get("liver_macromolecule_fine_offset_range", [-0.06, 0.06]),
                ),
                (-0.06, 0.06),
            )
            gamma = max(
                sample_interval(
                    rng,
                    raw_band.get(
                        "fine_gamma_range",
                        config.get("liver_macromolecule_fine_gamma_range", [0.0015, 0.008]),
                    ),
                    (0.0015, 0.008),
                ),
                np.finfo(float).eps,
            )
            sigma = max(
                sample_interval(
                    rng,
                    raw_band.get(
                        "fine_sigma_range",
                        config.get("liver_macromolecule_fine_sigma_range", [0.0025, 0.015]),
                    ),
                    (0.0025, 0.015),
                ),
                np.finfo(float).eps,
            )
            desired_height = target_height * sample_interval(rng, fine_fraction_range, (0.04, 0.16))
            curve, amplitude = _voigt_with_target_height(ppm, position, desired_height, gamma, sigma)
            background += curve
            components.append(
                {
                    "band_id": int(band_index),
                    "band_name": str(raw_band.get("name", f"MM band {band_index + 1}")),
                    "component_type": "fine_structure",
                    "component_role": "macromolecular_background",
                    "supervision": "ignore",
                    "position_ppm": float(position),
                    "amplitude": float(amplitude),
                    "target_height": float(desired_height),
                    "gamma": float(gamma),
                    "sigma": float(sigma),
                    "curve_y_max": float(np.max(curve)),
                    "curve_abs_max": float(np.max(np.abs(curve))),
                }
            )
        active_bands.append(
            {
                "name": str(raw_band.get("name", f"MM band {band_index + 1}")),
                "center_ppm": float(center),
                "target_height": float(target_height),
                "component_count": int(len(components) - band_component_start),
            }
        )

    roughness_ranges = config.get(
        "liver_macromolecule_roughness_p95_ranges",
        {
            "trace": [0.00005, 0.00020],
            "low": [0.00015, 0.00060],
            "medium": [0.00035, 0.00120],
            "high": [0.00060, 0.00200],
        },
    )
    roughness_target_p95 = sample_interval(
        rng,
        roughness_ranges.get(profile, [0.0, 0.0]),
        (0.0, 0.0),
    )
    roughness_sigma_points = sample_interval(
        rng,
        config.get("liver_macromolecule_roughness_sigma_points_range", [1.5, 5.0]),
        (1.5, 5.0),
    )
    roughness = np.zeros_like(ppm)
    if roughness_target_p95 > 0.0 and np.any(background > 0.0):
        roughness = _smooth_random_texture(ppm.size, rng, roughness_sigma_points)
        envelope = np.clip(background / max(float(np.max(background)), np.finfo(float).eps), 0.0, 1.0)
        envelope_floor = min(
            max(float(config.get("liver_macromolecule_roughness_envelope_floor", 0.08)), 0.0),
            1.0,
        )
        roughness *= envelope_floor + (1.0 - envelope_floor) * np.sqrt(envelope)
        current_p95 = float(np.percentile(np.abs(roughness), 95))
        if current_p95 > np.finfo(float).eps:
            roughness *= roughness_target_p95 / current_p95
            background += roughness

    reference_window = float(config.get("reference_window", 0.2))
    background[np.abs(ppm - float(config.get("reference_target_ppm", 0.0))) <= reference_window] = 0.0
    metadata.update(
        {
            "profile": profile,
            "profile_height": float(profile_height),
            "global_gain": float(global_gain),
            "shared_shift_ppm": float(shared_shift),
            "active_bands": active_bands,
            "component_count": int(len(components)),
            "pre_arpls_p95": float(np.percentile(np.abs(background), 95)),
            "pre_arpls_max": float(np.max(background)) if background.size else 0.0,
            "roughness": {
                "target_p95": float(roughness_target_p95),
                "actual_p95": float(np.percentile(np.abs(roughness), 95)) if roughness.size else 0.0,
                "sigma_points": float(roughness_sigma_points),
                "envelope_limited": True,
            },
        }
    )
    return background, components, metadata


def add_residual_texture(
    ppm: np.ndarray,
    rng: np.random.Generator,
    entries: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Add experimental residual structure as unlabeled, non-target chemistry.

    ``liver_residual_texture_target_p95`` is deliberately defined on the
    *final added texture* (after the per-spectrum gain).  This makes the
    parameter interpretable against the TSP-normalized saved spectrum and
    avoids silently suppressing the empirical fine structure twice.
    """
    metadata: dict[str, Any] = {"enabled": bool(entries), "supervision": "ignore"}
    if not entries:
        return np.zeros_like(ppm), metadata
    shift_range = tuple(float(value) for value in config.get("liver_residual_texture_shift_range", [-0.5, 0.5]))
    gain_range = tuple(float(value) for value in config.get("liver_residual_texture_gain_range", [0.8, 1.2]))
    count = max(1, int(config.get("liver_residual_texture_count", 1)))
    texture = np.zeros_like(ppm)
    sources = []
    replace = count > len(entries)
    source_indices = rng.choice(len(entries), size=count, replace=replace)
    for source_index in np.asarray(source_indices, dtype=int):
        entry = entries[int(source_index)]
        shift = float(rng.uniform(*shift_range))
        gain = (
            float(config.get("liver_residual_texture_gain", 0.7))
            * float(rng.uniform(*gain_range))
            / float(count)
        )
        source_ppm = np.asarray(entry["ppm"], dtype=float)
        source_texture = np.asarray(entry["texture"], dtype=float)
        target_p95 = float(config.get("liver_residual_texture_target_p95", 0.0))
        source_p95 = float(np.percentile(np.abs(source_texture), 95)) if source_texture.size else 0.0
        normalization_before_gain = 1.0
        if target_p95 > 0.0 and source_p95 > np.finfo(float).eps:
            normalization_before_gain = target_p95 / (source_p95 * max(abs(gain), np.finfo(float).eps))
            source_texture = source_texture * normalization_before_gain
        order = np.argsort(source_ppm)
        texture += np.interp(ppm - shift, source_ppm[order], source_texture[order], left=0.0, right=0.0) * gain
        sources.append(
            {
                "texture_id": entry.get("id"),
                "shift_ppm": shift,
                "gain": gain,
                "source_p95": source_p95,
                "normalization_before_gain": normalization_before_gain,
                "final_target_p95": target_p95 if target_p95 > 0.0 else None,
                "source_metadata": entry.get("metadata"),
            }
        )
    reference_window = float(config.get("reference_window", 0.2))
    texture[np.abs(ppm - float(config.get("reference_target_ppm", 0.0))) <= reference_window] = 0.0
    metadata.update(
        {
            "count": count,
            "sources": sources,
            "not_ground_truth": True,
            "component_role": "unlabeled_empirical_nuisance",
            "training_label": "ignore",
        }
    )
    return texture, metadata


def generate_one(
    spectrum_id: int,
    panel_rows: list[dict[str, str]],
    spinbase: dict[str, Any],
    config: dict[str, Any],
    rng: np.random.Generator,
    spinbase_path_for_reference: Path,
    include_standard: bool,
    metabolite_scale: float,
    water_entries: list[dict[str, Any]],
    baseline_entries: list[dict[str, Any]],
    residual_texture_entries: list[dict[str, Any]],
    domain_profile: str = "baseline",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    config, domain_profile_metadata = choose_liver_domain_profile(config, rng, domain_profile)
    ppm = np.linspace(
        float(config.get("ppm_min", -1.0)),
        float(config.get("ppm_max", 11.0)),
        int(config.get("n_points", 30000)),
    )
    phase_pivot = config.get("phase_pivot_ppm")
    phase_pivot_ppm = float(phase_pivot) if phase_pivot is not None else None
    phase = choose_phase_profile(config, rng)
    metabolites = sample_panel_metabolites(
        panel_rows,
        rng,
        target_concentration_scale=metabolite_scale
        * float(config.get("liver_metabolite_scale_multiplier", 1.0)),
        known_nuisance_concentration_scale=float(
            config.get("liver_known_nuisance_concentration_scale", 1.0)
        ),
        known_nuisance_presence_scale=float(config.get("liver_known_nuisance_presence_scale", 1.0)),
        known_nuisance_max=int(config.get("liver_known_nuisance_max", 0)),
    )
    lookup = metabolite_lookup(spinbase)
    std_lookup = standard_lookup(spinbase)

    clean_spectrum = np.zeros_like(ppm)
    components: list[dict[str, Any]] = []
    metabolites_used = []

    for item in metabolites:
        metabolite = lookup.get(str(item["hmdb_id"]).upper())
        if metabolite is None:
            continue
        curve, comps = add_signal_components(
            ppm=ppm,
            item=item,
            metabolite=metabolite,
            rng=rng,
            config=config,
            phase=phase,
            phase_pivot_ppm=phase_pivot_ppm,
        )
        clean_spectrum += curve
        components.extend(comps)
        metabolites_used.append(
            {
                "hmdb_id": item["hmdb_id"],
                "name": item.get("name") or metabolite.get("name"),
                "concentration": float(item["concentration"]),
                "panel": item.get("panel"),
                "presence_prob": float(item.get("presence_prob", 1.0)),
                "value_source": item.get("value_source"),
                "component_role": item.get("component_role", "target"),
                "supervision": item.get("supervision", "target"),
                "evidence_tier": item.get("evidence_tier"),
                "concentration_distribution": item.get("concentration_distribution", "uniform"),
                "component_count": len(comps),
            }
        )

    if include_standard:
        alias = str(config.get("standard_alias", "TSP-d4"))
        standard = std_lookup.get(alias.lower())
        if standard:
            item = {
                "hmdb_id": alias,
                "name": alias,
                "concentration": float(config.get("standard_concentration", 1.0)),
                "panel": "standard",
            }
            curve, comps = add_signal_components(
                ppm=ppm,
                item=item,
                metabolite={"signals": standard.get("signals", []), "name": alias},
                rng=rng,
                config=config,
                phase=phase,
                phase_pivot_ppm=phase_pivot_ppm,
                is_standard=True,
            )
            clean_spectrum += curve
            components.extend(comps)

    global_phase0 = float(rng.uniform(*phase["global_phase0_range"]))
    global_phase1 = float(rng.uniform(*phase["global_phase1_range"]))
    clean_spectrum = apply_phase_distortion(clean_spectrum, ppm, global_phase0, global_phase1, phase_pivot_ppm)
    for comp in components:
        comp["global_phase0_deg"] = float(global_phase0)
        comp["global_phase1_deg"] = float(global_phase1)

    intensity = clean_spectrum.copy()
    ppm, intensity, reference_shift, reference_scale = apply_reference_scaling(
        ppm=ppm,
        intensity=intensity,
        components=components,
        config=config,
        spinbase_path=spinbase_path_for_reference,
    )
    clean_spectrum = clean_spectrum * reference_scale
    unknown_nuisance, nuisance_components, unknown_family_count = add_unknown_nuisance_families(ppm, rng, config)
    intensity += unknown_nuisance
    components.extend(nuisance_components)
    macromolecular_background, macromolecular_components, macromolecular_metadata = (
        add_macromolecular_background(ppm, rng, config)
    )
    intensity += macromolecular_background
    residual_texture_stage = str(config.get("liver_residual_texture_stage", "pre_arpls")).strip().lower()
    if residual_texture_stage not in {"pre_arpls", "post_arpls"}:
        raise ValueError(f"Unsupported liver_residual_texture_stage: {residual_texture_stage}")
    residual_texture_metadata: dict[str, Any] = {
        "enabled": bool(residual_texture_entries),
        "stage": residual_texture_stage,
    }
    if residual_texture_stage == "pre_arpls":
        residual_texture, residual_texture_metadata = add_residual_texture(
            ppm, rng, residual_texture_entries, config
        )
        residual_texture_metadata["stage"] = residual_texture_stage
        intensity += residual_texture
    intensity, water_metadata, baseline_metadata = add_water_and_baseline(
        ppm=ppm,
        intensity=intensity,
        rng=rng,
        water_entries=water_entries,
        baseline_entries=baseline_entries,
        config=config,
    )
    intensity = add_noise(intensity, config, rng)
    correction_method = str(config.get("liver_baseline_correction", "arpls")).strip().lower()
    baseline_correction_metadata: dict[str, Any] = {"method": correction_method, "applied": False}
    if correction_method == "arpls":
        lam = float(config.get("liver_arpls_lam", config.get("baseline_fit_lam", 1e7)))
        ratio = float(config.get("liver_arpls_ratio", 1e-3))
        max_iter = int(config.get("liver_arpls_max_iter", 100))
        _baseline_fit, intensity = arpls_baseline(intensity, lam=lam, ratio=ratio, max_iter=max_iter)
        baseline_correction_metadata.update(
            {
                "applied": True,
                "lam": float(lam),
                "ratio": float(ratio),
                "max_iter": int(max_iter),
            }
        )
    elif correction_method not in {"none", ""}:
        raise ValueError(f"Unsupported liver_baseline_correction: {correction_method}")

    if residual_texture_stage == "post_arpls":
        residual_texture, residual_texture_metadata = add_residual_texture(
            ppm, rng, residual_texture_entries, config
        )
        residual_texture_metadata["stage"] = residual_texture_stage
        intensity += residual_texture

    intensity, final_reference_scale = scale_to_reference_window(
        ppm,
        intensity,
        target_ppm=float(config.get("reference_target_ppm", 0.0)),
        target_amp=float(config.get("reference_target_amp", 1.0)),
        window=float(config.get("reference_window", 0.2)),
    )
    if final_reference_scale != 1.0:
        scale_components(components, final_reference_scale)
        scale_components(macromolecular_components, final_reference_scale)
        macromolecular_metadata["final_scale_factor"] = float(final_reference_scale)
        for key in ("profile_height", "pre_arpls_p95", "pre_arpls_max"):
            if key in macromolecular_metadata:
                macromolecular_metadata[key] = float(macromolecular_metadata[key]) * float(final_reference_scale)
        for band in macromolecular_metadata.get("active_bands", []):
            band["target_height"] = float(band["target_height"]) * float(final_reference_scale)
        roughness_metadata = macromolecular_metadata.get("roughness", {})
        for key in ("target_p95", "actual_p95"):
            if key in roughness_metadata:
                roughness_metadata[key] = float(roughness_metadata[key]) * float(final_reference_scale)
    else:
        macromolecular_metadata["final_scale_factor"] = 1.0

    gt_peaks = [
        {
            "ppm": float(comp["position_ppm"]),
            "hmdb_id": comp["hmdb_id"],
            "name": comp["name"],
            "signal_index": comp["signal_index"],
            "peak_index": comp["peak_index"],
            "standard": bool(comp.get("standard", False)),
        }
        for comp in components
        if comp.get("component_role", "target") in {"target", "standard"}
    ]
    nuisance_peaks = [
        {
            "ppm": float(comp["position_ppm"]),
            "component_role": str(comp.get("component_role")),
            "name": comp.get("name"),
            "hmdb_id": comp.get("hmdb_id"),
            "panel": comp.get("panel"),
        }
        for comp in components
        if comp.get("component_role") in {"known_nuisance", "unknown_nuisance"}
    ]
    metadata = {
        "simulator": "spinforge_liver_ppm_voigt",
        "spectrum_id": int(spectrum_id),
        "metabolites_used": metabolites_used,
        "ground_truth_peaks": gt_peaks,
        "nuisance_peaks": nuisance_peaks,
        "voigt_components": components,
        "macromolecular_components": macromolecular_components,
        "generation": {
            "panel": str(config.get("metabolites_tsv_path", "data/metabolites_lists/liver_simulation_panel.tsv")),
            "spinbase_json_path": "data/spinbase/spinbase_hmdb_liver_tissue_1h.json",
            "artifact_spinbase_json_path": "data/spinbase/spinbase_1h.json",
            "baseline_library": bool(baseline_entries),
            "water_library": bool(water_entries),
            "uses_fid": False,
            "concentration_sampling": "panel_defined_uniform_or_log_uniform",
            "concentration_units": "uM_like_simulation_prior",
            "metabolite_concentration_scale": float(metabolite_scale),
            "known_nuisance_concentration_scale": float(
                config.get("liver_known_nuisance_concentration_scale", 1.0)
            ),
            "metabolite_scale_multiplier": float(config.get("liver_metabolite_scale_multiplier", 1.0)),
            "known_nuisance_presence_scale": float(config.get("liver_known_nuisance_presence_scale", 1.0)),
            "known_nuisance_max": int(config.get("liver_known_nuisance_max", 0)),
            "unknown_nuisance_families": int(unknown_family_count),
            "unknown_nuisance_height_scale": float(config.get("liver_unknown_height_scale", 1.0)),
            "macromolecules_enabled": bool(config.get("liver_macromolecules_enabled", False)),
            "standard_concentration": float(config.get("standard_concentration", 1.0)),
            "reference_target_amp": float(config.get("reference_target_amp", 1.0)),
            "domain_profile": domain_profile_metadata,
        },
        "reference_shift": float(reference_shift),
        "reference_scale_factor": float(reference_scale),
        "final_reference_scale_factor": float(final_reference_scale),
        "reference_scale_mode": str(config.get("reference_scale_mode", "height")),
        "standard_alias": str(config.get("standard_alias", "TSP-d4")) if include_standard else None,
        "phase": {
            "profile_tier": phase["tier"],
            "partial_phase_chance": float(phase["partial_phase_chance"]),
            "max_phase_degs": float(phase["max_phase_degs"]),
            "signal_phase_chance": float(phase["signal_phase_chance"]),
            "global_phase0_deg": float(global_phase0),
            "global_phase1_deg": float(global_phase1),
            "phase_pivot_ppm": float(phase_pivot_ppm) if phase_pivot_ppm is not None else None,
        },
        "baseline": baseline_metadata,
        "baseline_correction": baseline_correction_metadata,
        "water": water_metadata,
        "residual_texture": residual_texture_metadata,
        "macromolecular_background": macromolecular_metadata,
        "noise": {
            "noise_level": float(config.get("noise_level", 0.0)),
            "noise_colored_strength": float(config.get("noise_colored_strength", 0.0)),
            "noise_colored_window": int(config.get("noise_colored_window", 31)),
        },
        "config_subset": {
            "ppm_min": float(config.get("ppm_min", -1.0)),
            "ppm_max": float(config.get("ppm_max", 11.0)),
            "n_points": int(config.get("n_points", 30000)),
            "ppm_step": float(abs(ppm[1] - ppm[0])) if ppm.size > 1 else None,
            "gamma_range": [float(x) for x in config.get("gamma_range", [0.00018, 0.00034])],
            "sigma_range": [float(x) for x in config.get("sigma_range", [0.00128, 0.00155])],
            "shift_random": float(config.get("shift_random", 0.0)),
            "intra_signal_shift_range": [float(x) for x in config.get("intra_signal_shift_range", [0.0, 0.0])],
            "hierarchical_shift_enabled": bool(config.get("liver_hierarchical_shift_enabled", False)),
            "metabolite_shift_range": [
                float(x) for x in config.get("liver_metabolite_shift_range", [0.0, 0.0])
            ],
            "signal_shift_range": [
                float(x) for x in config.get("liver_signal_shift_range", [-float(config.get("shift_random", 0.0)), float(config.get("shift_random", 0.0))])
            ],
            "line_shift_range": [
                float(x) for x in config.get("liver_line_shift_range", config.get("intra_signal_shift_range", [0.0, 0.0]))
            ],
            "concentration_mode": str(config.get("concentration_mode", "integral")),
            "metabolite_concentration_scale": float(metabolite_scale),
            "known_nuisance_concentration_scale": float(
                config.get("liver_known_nuisance_concentration_scale", 1.0)
            ),
            "known_nuisance_presence_scale": float(config.get("liver_known_nuisance_presence_scale", 1.0)),
            "standard_concentration": float(config.get("standard_concentration", 1.0)),
            "reference_scale_mode": str(config.get("reference_scale_mode", "height")),
            "reference_target_amp": float(config.get("reference_target_amp", 1.0)),
            "final_reference_scale_factor": float(final_reference_scale),
            "baseline_correction": baseline_correction_metadata,
        },
    }
    return ppm, intensity, metadata


def write_h5(path: Path, spectra: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]], dataset_metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5f:
        h5f.attrs["metadata"] = json.dumps(dataset_metadata)
        for idx, (ppm, intensity, metadata) in enumerate(spectra):
            group = h5f.create_group(spectrum_group_name(idx))
            group.create_dataset("ppm", data=ppm, compression="gzip")
            group.create_dataset("intensity", data=intensity, compression="gzip")
            group.attrs["metadata"] = json.dumps(metadata)
    path.with_suffix(path.suffix + ".metadata.json").write_text(
        json.dumps(dataset_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def embed_deeppicker_results(hdf5_path: Path, deeppicker_result: dict[str, Any]) -> None:
    spectra_by_id = {
        str(spectrum.get("spectrum_id")): spectrum
        for spectrum in deeppicker_result.get("spectra") or []
        if spectrum.get("spectrum_id")
    }
    root_metadata = {
        "tool": deeppicker_result.get("tool"),
        "output_json": deeppicker_result.get("output_json"),
        "deep_build": deeppicker_result.get("deep_build"),
        "workdir": deeppicker_result.get("workdir"),
        "args": deeppicker_result.get("args"),
        "num_spectra": len(spectra_by_id),
    }
    with h5py.File(hdf5_path, "a") as h5f:
        existing = {}
        raw_root = h5f.attrs.get("metadata")
        if raw_root is not None:
            if isinstance(raw_root, bytes):
                raw_root = raw_root.decode("utf-8")
            existing = json.loads(str(raw_root))
        existing["deeppicker"] = root_metadata
        h5f.attrs["metadata"] = json.dumps(existing, ensure_ascii=False)
        for group_name, dp in spectra_by_id.items():
            if group_name not in h5f:
                continue
            group = h5f[group_name]
            metadata = {}
            raw = group.attrs.get("metadata")
            if raw is not None:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                metadata = json.loads(str(raw))
            metadata["deeppicker"] = {
                "status": dp.get("status"),
                "counts": dp.get("counts"),
                "paths": dp.get("paths"),
                "export": dp.get("export"),
                "quality": dp.get("quality"),
                "picked_peaks": dp.get("picked_peaks"),
                "fitted_peaks": dp.get("fitted_peaks"),
                "fit": dp.get("fit"),
            }
            group.attrs["metadata"] = json.dumps(metadata, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--config-overlay",
        type=Path,
        default=None,
        help="Optional experiment-specific YAML merged recursively over --config",
    )
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--spinbase", type=Path, default=DEFAULT_LIVER_SPINBASE)
    parser.add_argument("--artifact-spinbase", type=Path, default=DEFAULT_GLOBAL_SPINBASE)
    parser.add_argument("--baseline-library", type=Path, default=DEFAULT_BASELINE_LIBRARY)
    parser.add_argument("--water-library", type=Path, default=DEFAULT_WATER_LIBRARY)
    parser.add_argument("--residual-texture-library", type=Path, default=DEFAULT_RESIDUAL_TEXTURE_LIBRARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-spectra", type=int, default=5)
    parser.add_argument("--points", type=int, default=DEFAULT_LIVER_POINTS, help="Number of points in each generated spectrum")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--domain-profile",
        choices=["baseline", "expanded", "matched", "universal_v2", "universal_v2_calibrated"],
        default="baseline",
        help=(
            "baseline preserves the pre-t002 distribution exactly; expanded mixes it with "
            "moderately texture-rich and nuisance-rich spectra; matched keeps those variants "
            "but makes most spectra experimentally texture-rich after arPLS; universal_v2 "
            "activates only settings supplied by the liver-v2 config overlay; "
            "universal_v2_calibrated retains v2 shifts/MM and samples a controlled "
            "synthetic nuisance-density mixture."
        ),
    )
    parser.add_argument("--standard-concentration", type=float, default=None)
    parser.add_argument("--reference-target-amp", type=float, default=None)
    parser.add_argument("--reference-scale-mode", choices=["height", "integral", "none"], default=None)
    parser.add_argument(
        "--metabolite-scale",
        type=float,
        default=None,
        help="Runtime multiplier for liver panel concentrations before spectrum generation",
    )
    parser.add_argument(
        "--known-nuisance-scale",
        type=float,
        default=1.0,
        help="Independent concentration multiplier for known cross-biofluid nuisance metabolites",
    )
    parser.add_argument(
        "--known-nuisance-presence-scale",
        type=float,
        default=1.0,
        help="Multiplier of panel presence probabilities for known cross-biofluid nuisance metabolites",
    )
    parser.add_argument("--no-baseline-library", action="store_true")
    parser.add_argument("--no-water-library", action="store_true")
    parser.add_argument("--no-residual-texture", action="store_true")
    parser.add_argument("--baseline-correction", choices=["arpls", "none"], default="arpls")
    parser.add_argument(
        "--arpls-lam",
        type=float,
        default=1e5,
        help="arPLS lambda; 1e5 matches package_random_liver_presat_h5.py",
    )
    parser.add_argument("--arpls-ratio", type=float, default=1e-3)
    parser.add_argument("--arpls-max-iter", type=int, default=100)
    parser.add_argument("--baseline-gain", type=float, default=None)
    parser.add_argument("--water-gain", type=float, default=None)
    parser.add_argument("--residual-texture-gain", type=float, default=0.7)
    parser.add_argument("--residual-texture-count", type=int, default=1)
    parser.add_argument(
        "--residual-texture-stage",
        choices=["pre_arpls", "post_arpls"],
        default="pre_arpls",
        help="Add residual texture before or after arPLS; DeepPicker-derived reconstructions use post_arpls",
    )
    parser.add_argument(
        "--residual-texture-shift-range",
        type=float,
        nargs=2,
        metavar=("MIN_PPM", "MAX_PPM"),
        default=(-0.025, 0.025),
        help="Small ppm jitter for experimental residual texture; preserve its regional density",
    )
    parser.add_argument(
        "--residual-texture-target-p95",
        type=float,
        default=0.0,
        help="Normalize each selected experimental texture to this absolute p95 before its gain; 0 keeps native scale",
    )
    parser.add_argument(
        "--known-nuisance-max",
        type=int,
        default=12,
        help="Maximum sampled cross-biofluid metabolites with real peaklists per spectrum",
    )
    parser.add_argument(
        "--unknown-nuisance-families",
        type=int,
        default=0,
        help="Number of unlabeled synthetic weak-resonance families per spectrum",
    )
    parser.add_argument(
        "--unknown-nuisance-height-scale",
        type=float,
        default=1.0,
        help="Multiplier of weak unknown-resonance heights after initial TSP normalization",
    )
    parser.add_argument("--run-deeppicker", action="store_true", help="Run DeepPicker on generated spectra after writing HDF5")
    parser.add_argument("--deeppicker-output", type=Path, default=None)
    parser.add_argument("--deeppicker-workdir", type=Path, default=None)
    parser.add_argument("--deep-build", type=Path, default=DEFAULT_DEEP_BUILD)
    parser.add_argument("--deeppicker-scale", type=float, default=5.5)
    parser.add_argument("--deeppicker-scale2", type=float, default=3.0)
    parser.add_argument("--deeppicker-model", type=int, default=2)
    parser.add_argument("--deeppicker-maxround", type=int, default=50)
    parser.add_argument("--deeppicker-combine", type=float, default=0.01)
    parser.add_argument("--no-embed-deeppicker", action="store_true", help="Keep DeepPicker results only in JSON")
    parser.add_argument(
        "--keep-deeppicker-raw-files",
        action="store_true",
        help="Keep raw DeepPicker recon.json and input txt files after compact results are embedded",
    )
    parser.add_argument(
        "--h5-flush-every",
        type=int,
        default=10,
        help="Flush the generated HDF5 after this many spectra; 1 is safest, 10 is the default",
    )
    parser.add_argument("--no-standard", action="store_true", help="Do not add TSP/DSS standard peaks")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    if args.config_overlay is not None:
        config = merge_config(config, read_config(args.config_overlay))
    config["spinbase_json_path"] = str(args.spinbase)
    config["artifact_spinbase_json_path"] = str(args.artifact_spinbase)
    config["metabolites_tsv_path"] = str(args.panel)
    config["n_points"] = int(args.points)
    config["use_water_library"] = not bool(args.no_water_library)
    config["use_residual_texture_library"] = not bool(args.no_residual_texture)
    config["use_baseline_library"] = not bool(args.no_baseline_library)
    config["baseline_correct_before_save"] = False
    config["liver_baseline_correction"] = str(args.baseline_correction)
    config["liver_arpls_lam"] = float(args.arpls_lam)
    config["liver_arpls_ratio"] = float(args.arpls_ratio)
    config["liver_arpls_max_iter"] = int(args.arpls_max_iter)
    config["liver_known_nuisance_max"] = int(args.known_nuisance_max)
    config["liver_known_nuisance_concentration_scale"] = float(args.known_nuisance_scale)
    config["liver_known_nuisance_presence_scale"] = float(args.known_nuisance_presence_scale)
    config["liver_unknown_nuisance_families"] = int(args.unknown_nuisance_families)
    config["liver_unknown_height_scale"] = float(args.unknown_nuisance_height_scale)
    config["liver_residual_texture_gain"] = float(args.residual_texture_gain)
    config["liver_residual_texture_count"] = int(args.residual_texture_count)
    config["liver_residual_texture_stage"] = str(args.residual_texture_stage)
    config["liver_residual_texture_shift_range"] = [
        float(args.residual_texture_shift_range[0]),
        float(args.residual_texture_shift_range[1]),
    ]
    config["liver_residual_texture_target_p95"] = float(args.residual_texture_target_p95)
    # Match the FID-first simulator's effective reference scale.  The legacy
    # ppm-domain config keeps TSP at 1e6 for ML-scale arrays, which makes liver
    # metabolites visually vanish in this analysis/debugging H5.
    config["standard_concentration"] = float(config.get("fid_standard_concentration", 15000.0))
    config["reference_scale_mode"] = str(config.get("fid_reference_scale_mode", "height"))
    config["reference_target_amp"] = float(config.get("fid_reference_target_amp", 1.0))
    if args.standard_concentration is not None:
        config["standard_concentration"] = float(args.standard_concentration)
    if args.reference_target_amp is not None:
        config["reference_target_amp"] = float(args.reference_target_amp)
    if args.reference_scale_mode is not None:
        config["reference_scale_mode"] = str(args.reference_scale_mode)
    if args.baseline_gain is not None:
        config["liver_baseline_gain"] = float(args.baseline_gain)
    if args.water_gain is not None:
        config["liver_water_gain"] = float(args.water_gain)
    metabolite_scale = (
        float(args.metabolite_scale)
        if args.metabolite_scale is not None
        else float(config.get("liver_metabolite_scale", 1.0))
    )

    seed = args.seed if args.seed is not None else config.get("seed_rng")
    rng = np.random.default_rng(seed)
    spinbase = load_spinbase(_resolve(args.spinbase), _resolve(args.artifact_spinbase))
    panel_rows = read_panel(_resolve(args.panel))
    baseline_entries: list[dict[str, Any]] = []
    if config["use_baseline_library"]:
        baseline_path = _resolve(args.baseline_library)
        if baseline_path.is_file():
            baseline_entries = load_baseline_library(str(baseline_path))
        else:
            print(f"[WARN] baseline library not found; generating without baseline: {baseline_path}")
    water_entries: list[dict[str, Any]] = []
    if config["use_water_library"]:
        water_path = _resolve(args.water_library)
        if water_path.is_file():
            water_entries = load_water_library(str(water_path))
        else:
            print(f"[WARN] water library not found; generating without water: {water_path}")
    residual_texture_entries: list[dict[str, Any]] = []
    if config["use_residual_texture_library"]:
        texture_path = _resolve(args.residual_texture_library)
        if texture_path.is_file():
            residual_texture_entries = load_residual_texture_library(str(texture_path))
        else:
            print(f"[WARN] residual texture library not found; generating without texture: {texture_path}")
    dataset_metadata = {
        "simulator": "spinforge_liver_ppm_voigt",
        "num_spectra": int(args.num_spectra),
        "seed": seed,
        "config": str(args.config),
        "config_overlay": str(args.config_overlay) if args.config_overlay is not None else None,
        "panel": str(args.panel),
        "spinbase": str(args.spinbase),
        "artifact_spinbase": str(args.artifact_spinbase),
        "baseline_library": bool(baseline_entries),
        "baseline_library_path": str(args.baseline_library),
        "water_library": bool(water_entries),
        "water_library_path": str(args.water_library),
        "residual_texture_library": bool(residual_texture_entries),
        "residual_texture_library_path": str(args.residual_texture_library),
        "residual_texture_gain": float(args.residual_texture_gain),
        "residual_texture_count": int(args.residual_texture_count),
        "residual_texture_stage": str(args.residual_texture_stage),
        "residual_texture_shift_range": [float(value) for value in args.residual_texture_shift_range],
        "residual_texture_target_p95": float(args.residual_texture_target_p95),
        "uses_fid": False,
        "domain_profile": str(args.domain_profile),
        "metabolite_concentration_scale": float(metabolite_scale),
        "known_nuisance_concentration_scale": float(args.known_nuisance_scale),
        "known_nuisance_presence_scale": float(args.known_nuisance_presence_scale),
        "known_nuisance_max": int(args.known_nuisance_max),
        "unknown_nuisance_families": int(args.unknown_nuisance_families),
        "unknown_nuisance_height_scale": float(args.unknown_nuisance_height_scale),
        "macromolecules_enabled": bool(config.get("liver_macromolecules_enabled", False)),
        "hierarchical_shift_enabled": bool(config.get("liver_hierarchical_shift_enabled", False)),
        "biological_scope": (
            "liver_presat_cross_species"
            if args.domain_profile in {"universal_v2", "universal_v2_calibrated"}
            else "liver_presat"
        ),
        "species_conditioned": False,
        "baseline_correction": {
            "method": str(args.baseline_correction),
            "lam": float(args.arpls_lam),
            "ratio": float(args.arpls_ratio),
            "max_iter": int(args.arpls_max_iter),
        },
    }
    output_h5 = _resolve(args.output)
    output_h5.parent.mkdir(parents=True, exist_ok=True)
    flush_every = max(1, int(args.h5_flush_every))
    domain_profile_counts: dict[str, int] = {}
    with h5py.File(output_h5, "w") as h5f:
        h5f.attrs["metadata"] = json.dumps(dataset_metadata, ensure_ascii=False)
        for idx in range(int(args.num_spectra)):
            ppm, intensity, metadata = generate_one(
                spectrum_id=idx,
                panel_rows=panel_rows,
                spinbase=spinbase,
                config=config,
                rng=rng,
                spinbase_path_for_reference=_resolve(args.spinbase),
                include_standard=not args.no_standard,
                metabolite_scale=metabolite_scale,
                water_entries=water_entries,
                baseline_entries=baseline_entries,
                residual_texture_entries=residual_texture_entries,
                domain_profile=str(args.domain_profile),
            )
            selected_profile = str(metadata["generation"]["domain_profile"]["selected"])
            domain_profile_counts[selected_profile] = domain_profile_counts.get(selected_profile, 0) + 1
            group = h5f.create_group(spectrum_group_name(idx))
            group.create_dataset("ppm", data=ppm, compression="gzip")
            group.create_dataset("intensity", data=intensity, compression="gzip")
            group.attrs["metadata"] = json.dumps(metadata, ensure_ascii=False)
            if (idx + 1) % flush_every == 0 or idx + 1 == int(args.num_spectra):
                h5f.flush()
            print(
                f"[INFO] {spectrum_group_name(idx)}: metabolites={len(metadata['metabolites_used'])} "
                f"gt_peaks={len(metadata['ground_truth_peaks'])} components={len(metadata['voigt_components'])}",
                flush=True,
            )
        dataset_metadata["domain_profile_counts"] = domain_profile_counts
        h5f.attrs["metadata"] = json.dumps(dataset_metadata, ensure_ascii=False)
    output_h5.with_suffix(output_h5.suffix + ".metadata.json").write_text(
        json.dumps(dataset_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[OK] wrote {args.num_spectra} liver spectrum/spectra to {output_h5}")
    if args.run_deeppicker:
        dp_output = args.deeppicker_output or output_h5.with_suffix(output_h5.suffix + ".deeppicker.json")
        dp_args = argparse.Namespace(
            hdf5=str(output_h5),
            spectra="all",
            output=str(_resolve(dp_output)),
            workdir=str(_resolve(args.deeppicker_workdir)) if args.deeppicker_workdir else None,
            deep_build=str(_resolve(args.deep_build)),
            scale=float(args.deeppicker_scale),
            scale2=float(args.deeppicker_scale2),
            model=int(args.deeppicker_model),
            interp_step=1.0,
            negative=False,
            fit_method="voigt",
            maxround=int(args.deeppicker_maxround),
            combine=float(args.deeppicker_combine),
            individual=False,
            remove_failed=True,
            max_fit_to_local_height=5.0,
            intensity_scale=1.0,
            resume_existing=True,
            flush_every=1,
            prune_raw_recon=not bool(args.keep_deeppicker_raw_files) and not bool(args.no_embed_deeppicker),
            prune_input_txt=not bool(args.keep_deeppicker_raw_files) and not bool(args.no_embed_deeppicker),
        )
        result = run_deeppicker_h5_streaming(dp_args, embed_hdf5=not bool(args.no_embed_deeppicker))
        summary = result["summary"]
        print(
            "[OK] DeepPicker on generated H5: "
            f"ok={summary['ok']}/{summary['requested']} executed={summary['executed']} "
            f"json={result['output_json']}"
        )
        if not args.no_embed_deeppicker:
            print(f"[OK] embedded compact DeepPicker metadata into {output_h5}")


if __name__ == "__main__":
    main()

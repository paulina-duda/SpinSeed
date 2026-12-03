#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FID-first spectrum simulator for SpinForge.

This module builds a synthetic complex FID from spinbase line parameters and
then derives the frequency-domain spectrum with FFT.  It is intentionally kept
separate from ``spinforge_simulator.py`` so the existing ppm-domain simulator
can remain unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spinforge_simulator import merge_spinbases, read_spinbase
from spinforge_paths import DATA_ROOT, expand_data_paths
from spinforge_h5 import spectrum_group_name


DEFAULT_FREQ_MHZ = 500.0


@dataclass(frozen=True)
class FidAxes:
    n_points: int
    sf_mhz: float
    fs_hz: float
    fs_ppm: float
    o1p_ppm: float
    o1_hz: float
    dt_s: float
    time_s: np.ndarray
    freq_hz: np.ndarray
    ppm: np.ndarray


@dataclass(frozen=True)
class FidLine:
    hmdb_id: str
    name: str
    signal_index: int
    position_ppm: float
    amplitude: float
    gamma_ppm: float
    sigma_ppm: float
    phase_deg: float = 0.0


def fid_line_to_metadata(line: FidLine, amplitude_scale: float = 1.0) -> dict:
    return {
        "hmdb_id": str(line.hmdb_id),
        "name": str(line.name),
        "signal_index": int(line.signal_index),
        "position_ppm": float(line.position_ppm),
        "amplitude": float(line.amplitude) * float(amplitude_scale),
        "gamma_ppm": float(line.gamma_ppm),
        "sigma_ppm": float(line.sigma_ppm),
        "phase_deg": float(line.phase_deg),
    }


def read_config(config_path: str | Path) -> dict:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        return expand_data_paths(yaml.safe_load(handle))


def build_fid_axes(
    ppm_min: float,
    ppm_max: float,
    n_points: int,
    sf_mhz: float = DEFAULT_FREQ_MHZ,
    o1p_ppm: float | None = None,
) -> FidAxes:
    """Create time, Hz, and ppm axes consistent with numpy FFT conventions."""
    ppm_min = float(ppm_min)
    ppm_max = float(ppm_max)
    n_points = int(n_points)
    sf_mhz = float(sf_mhz)
    if n_points < 2:
        raise ValueError("n_points must be >= 2")
    if sf_mhz <= 0:
        raise ValueError("sf_mhz must be positive")

    low, high = sorted((ppm_min, ppm_max))
    fs_ppm = high - low
    if fs_ppm <= 0:
        raise ValueError("ppm range must have non-zero width")
    if o1p_ppm is None:
        o1p_ppm = 0.5 * (low + high)
    o1p_ppm = float(o1p_ppm)

    fs_hz = fs_ppm * sf_mhz
    dt_s = 1.0 / fs_hz
    time_s = np.arange(n_points, dtype=float) * dt_s
    freq_hz = np.fft.fftshift(np.fft.fftfreq(n_points, d=dt_s))
    ppm = freq_hz / sf_mhz + o1p_ppm
    return FidAxes(
        n_points=n_points,
        sf_mhz=sf_mhz,
        fs_hz=fs_hz,
        fs_ppm=fs_ppm,
        o1p_ppm=o1p_ppm,
        o1_hz=o1p_ppm * sf_mhz,
        dt_s=dt_s,
        time_s=time_s,
        freq_hz=freq_hz,
        ppm=ppm,
    )


def ppm_to_hz(ppm: float | np.ndarray, axes: FidAxes) -> float | np.ndarray:
    return (np.asarray(ppm, dtype=float) - axes.o1p_ppm) * axes.sf_mhz


def _safe_float(value, default: float | None = None) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(out):
        return default
    return out


def _signal_amplitudes(signal: dict, concentration: float, concentration_mode: str) -> list[float]:
    heights = [float(x) for x in signal.get("heights") or [1.0]]
    base_intensity = _safe_float(signal.get("intensity"), 1.0) or 1.0
    concentration = max(float(concentration), 0.0)
    concentration_mode = str(concentration_mode).strip().lower()

    if concentration_mode == "integral":
        sum_heights = float(sum(heights)) or 1.0
        n_h = _safe_float(signal.get("nH"), None)
        target_integral = concentration * (float(n_h) if n_h and n_h > 0 else base_intensity * sum_heights)
        return [float(h) * target_integral / sum_heights for h in heights]

    return [float(h) * concentration * base_intensity for h in heights]


def _phase_for_position(
    position_ppm: float,
    rng: np.random.Generator,
    phase0_range: tuple[float, float],
    phase1_range: tuple[float, float],
    phase_pivot_ppm: float,
    fs_ppm: float,
) -> float:
    phase0 = float(rng.uniform(*phase0_range))
    phase1 = float(rng.uniform(*phase1_range))
    width = max(abs(float(fs_ppm)), 1e-12)
    return phase0 + phase1 * ((float(position_ppm) - float(phase_pivot_ppm)) / width)


def _find_metabolite(spinbase_data: dict, hmdb_id: str) -> dict | None:
    target = str(hmdb_id).strip().upper()
    for metabolite in spinbase_data.get("metabolites", []) or []:
        if str(metabolite.get("hmdb_id", "")).strip().upper() == target:
            return metabolite
    return None


def _find_standard(spinbase_data: dict, alias: str) -> dict | None:
    target = str(alias).strip().lower()
    for standard in spinbase_data.get("standards", []) or []:
        if str(standard.get("alias", "")).strip().lower() == target:
            return standard
    return None


def lines_from_spinbase(
    spinbase_data: dict,
    metabolites_with_conc: Iterable[tuple[str, float]],
    axes: FidAxes,
    rng: np.random.Generator,
    gamma_range: tuple[float, float],
    sigma_range: tuple[float, float],
    shift_random: float = 0.0,
    intra_signal_shift_range: tuple[float, float] = (0.0, 0.0),
    concentration_mode: str = "integral",
    signal_phase_chance: float = 0.0,
    signal_phase0_range: tuple[float, float] = (0.0, 0.0),
    signal_phase1_range: tuple[float, float] = (0.0, 0.0),
    phase_pivot_ppm: float | None = None,
) -> list[FidLine]:
    """Convert spinbase signals into FID line records."""
    lines: list[FidLine] = []
    if phase_pivot_ppm is None:
        phase_pivot_ppm = axes.o1p_ppm

    for hmdb_id, concentration in metabolites_with_conc:
        metabolite = _find_metabolite(spinbase_data, hmdb_id)
        if metabolite is None:
            continue
        name = str(metabolite.get("name") or hmdb_id)
        metabolite_shift = float(rng.uniform(-shift_random, shift_random))
        for signal_index, signal in enumerate(metabolite.get("signals", []) or []):
            positions = [float(x) for x in signal.get("positions") or [signal.get("center", 0.0)]]
            amplitudes = _signal_amplitudes(signal, concentration, concentration_mode)
            if len(amplitudes) < len(positions):
                amplitudes.extend([amplitudes[-1] if amplitudes else 0.0] * (len(positions) - len(amplitudes)))
            gamma_ppm = float(rng.uniform(*gamma_range))
            sigma_ppm = float(rng.uniform(*sigma_range))
            phase_deg = 0.0
            if float(signal_phase_chance) > 0 and rng.random() < float(signal_phase_chance):
                center = _safe_float(signal.get("center"), float(np.mean(positions))) or float(np.mean(positions))
                phase_deg = _phase_for_position(
                    center + metabolite_shift,
                    rng,
                    signal_phase0_range,
                    signal_phase1_range,
                    float(phase_pivot_ppm),
                    axes.fs_ppm,
                )
            for pos, amp in zip(positions, amplitudes):
                local_shift = float(rng.uniform(*intra_signal_shift_range))
                lines.append(
                    FidLine(
                        hmdb_id=str(hmdb_id).strip().upper(),
                        name=name,
                        signal_index=int(signal_index),
                        position_ppm=float(pos) + metabolite_shift + local_shift,
                        amplitude=float(amp),
                        gamma_ppm=gamma_ppm,
                        sigma_ppm=sigma_ppm,
                        phase_deg=phase_deg,
                    )
                )
    return lines


def standard_lines_from_spinbase(
    spinbase_data: dict,
    alias: str,
    concentration: float,
    axes: FidAxes,
    rng: np.random.Generator,
    gamma_ppm: float,
    sigma_ppm: float,
    concentration_mode: str = "integral",
) -> list[FidLine]:
    standard = _find_standard(spinbase_data, alias)
    if standard is None:
        return []
    lines: list[FidLine] = []
    name = str(standard.get("name") or alias)
    for signal_index, signal in enumerate(standard.get("signals", []) or []):
        positions = [float(x) for x in signal.get("positions") or [signal.get("center", 0.0)]]
        amplitudes = _signal_amplitudes(signal, concentration, concentration_mode)
        if len(amplitudes) < len(positions):
            amplitudes.extend([amplitudes[-1] if amplitudes else 0.0] * (len(positions) - len(amplitudes)))
        for pos, amp in zip(positions, amplitudes):
            lines.append(
                FidLine(
                    hmdb_id=str(alias),
                    name=name,
                    signal_index=int(signal_index),
                    position_ppm=float(pos),
                    amplitude=float(amp),
                    gamma_ppm=float(gamma_ppm),
                    sigma_ppm=float(sigma_ppm),
                    phase_deg=0.0,
                )
            )
    return lines


def fid_from_lines(lines: Iterable[FidLine], axes: FidAxes) -> np.ndarray:
    """Build a complex FID as a sum of damped oscillators."""
    t = axes.time_s
    fid = np.zeros(axes.n_points, dtype=np.complex128)
    for line in lines:
        freq_hz = float(ppm_to_hz(line.position_ppm, axes))
        gamma_hz = max(abs(float(line.gamma_ppm) * axes.sf_mhz), 1e-12)
        sigma_hz = max(abs(float(line.sigma_ppm) * axes.sf_mhz), 0.0)
        phase_rad = np.deg2rad(float(line.phase_deg))
        lorentz_decay = np.exp(-2.0 * np.pi * gamma_hz * t)
        gauss_decay = np.exp(-2.0 * (np.pi * sigma_hz * t) ** 2)
        oscillator = np.exp(1j * (2.0 * np.pi * freq_hz * t + phase_rad))
        fid += float(line.amplitude) * lorentz_decay * gauss_decay * oscillator
    return fid


def spectrum_from_fid(fid: np.ndarray, mode: str = "real") -> np.ndarray:
    """Return a frequency-domain spectrum from a complex FID."""
    spec = np.fft.fftshift(np.fft.fft(fid)) / max(len(fid), 1)
    mode = str(mode).strip().lower()
    if mode == "complex":
        return spec
    if mode == "magnitude":
        return np.abs(spec)
    if mode == "imag":
        return np.imag(spec)
    return np.real(spec)


def add_complex_fid_noise(fid: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    sigma = float(sigma)
    if sigma <= 0:
        return fid
    noise = rng.normal(0.0, sigma, size=fid.shape) + 1j * rng.normal(0.0, sigma, size=fid.shape)
    return fid + noise


def scale_to_reference_height(
    ppm: np.ndarray,
    intensity: np.ndarray,
    reference_ppm: float,
    target_amp: float,
    window: float,
) -> tuple[np.ndarray, float]:
    low = float(reference_ppm) - float(window)
    high = float(reference_ppm) + float(window)
    mask = (ppm >= low) & (ppm <= high)
    if not np.any(mask):
        return intensity, 1.0
    peak = float(np.max(np.abs(intensity[mask])))
    if peak <= 0:
        return intensity, 1.0
    scale = float(target_amp) / peak
    return intensity * scale, scale


def read_metabolites_tsv(tsv_path: str | Path, rng: np.random.Generator) -> list[tuple[str, float]]:
    """Read HMDB IDs and midpoint concentrations from a SpinForge panel TSV."""
    path = Path(tsv_path)
    if not path.is_file():
        raise FileNotFoundError(f"metabolites TSV not found: {path}")
    df = pd.read_csv(path, sep="\t")
    if "hmdb_id" not in df.columns:
        raise ValueError("metabolites TSV must contain hmdb_id")

    min_col = next((c for c in df.columns if c.lower().startswith("min_")), None)
    max_col = next((c for c in df.columns if c.lower().startswith("max_")), None)
    out: list[tuple[str, float]] = []
    for _, row in df.iterrows():
        hmdb_id = str(row.get("hmdb_id", "")).strip()
        if not hmdb_id or hmdb_id.upper() == "TSP-D4":
            continue
        presence_prob = _safe_float(row.get("presence_prob"), 1.0)
        presence_prob = min(max(float(presence_prob), 0.0), 1.0)
        if rng.random() >= presence_prob:
            continue
        c_min = _safe_float(row.get(min_col), None) if min_col else None
        c_max = _safe_float(row.get(max_col), None) if max_col else None
        if c_min is None and c_max is None:
            concentration = 1.0
        elif c_min is None:
            concentration = max(float(c_max), 0.0)
        elif c_max is None:
            concentration = max(float(c_min), 0.0)
        else:
            lo, hi = sorted((max(float(c_min), 0.0), max(float(c_max), 0.0)))
            concentration = float(rng.uniform(lo, hi)) if hi > lo else lo
        out.append((hmdb_id, concentration))
    return out


def simulate_fid_spectrum(
    spinbase_data: dict,
    metabolites_with_conc: Iterable[tuple[str, float]],
    config: dict,
    rng: np.random.Generator,
) -> tuple[FidAxes, np.ndarray, np.ndarray, list[FidLine], dict]:
    metabolites_with_conc = list(metabolites_with_conc)
    ppm_min = float(config.get("ppm_min", -1.0))
    ppm_max = float(config.get("ppm_max", 11.0))
    n_points = int(config.get("n_points", 30000))
    sf_mhz = float(config.get("freq_mhz", DEFAULT_FREQ_MHZ))
    axes = build_fid_axes(ppm_min, ppm_max, n_points, sf_mhz=sf_mhz)

    gamma_range = tuple(float(x) for x in config.get("gamma_range", [0.0002, 0.001]))
    sigma_range = tuple(float(x) for x in config.get("sigma_range", [0.002, 0.003]))
    concentration_mode = str(config.get("concentration_mode", "integral")).strip().lower()
    phase_pivot_ppm = config.get("phase_pivot_ppm", axes.o1p_ppm)
    if phase_pivot_ppm is None:
        phase_pivot_ppm = axes.o1p_ppm

    lines = lines_from_spinbase(
        spinbase_data=spinbase_data,
        metabolites_with_conc=metabolites_with_conc,
        axes=axes,
        rng=rng,
        gamma_range=gamma_range,
        sigma_range=sigma_range,
        shift_random=float(config.get("shift_random", 0.0)),
        intra_signal_shift_range=tuple(float(x) for x in config.get("intra_signal_shift_range", [0.0, 0.0])),
        concentration_mode=concentration_mode,
        signal_phase_chance=float(config.get("signal_phase_chance", 0.0)),
        signal_phase0_range=tuple(float(x) for x in config.get("signal_phase0_range", [0.0, 0.0])),
        signal_phase1_range=tuple(float(x) for x in config.get("signal_phase1_range", [0.0, 0.0])),
        phase_pivot_ppm=float(phase_pivot_ppm),
    )

    standard_alias = str(config.get("standard_alias", "TSP-d4"))
    if standard_alias:
        lines.extend(
            standard_lines_from_spinbase(
                spinbase_data=spinbase_data,
                alias=standard_alias,
                concentration=float(config.get("standard_concentration", 1.0e6)),
                axes=axes,
                rng=rng,
                gamma_ppm=float(config.get("water_tsp_gamma", gamma_range[0])),
                sigma_ppm=float(config.get("water_tsp_sigma", sigma_range[0])),
                concentration_mode=concentration_mode,
            )
        )

    fid = fid_from_lines(lines, axes)
    fid = add_complex_fid_noise(fid, float(config.get("fid_noise_level", config.get("noise_level", 0.0))), rng)
    intensity = spectrum_from_fid(fid, mode=str(config.get("fid_spectrum_mode", "real")))

    reference_scale = 1.0
    if str(config.get("reference_scale_mode", "height")).strip().lower() == "height":
        intensity, reference_scale = scale_to_reference_height(
            ppm=axes.ppm,
            intensity=np.asarray(intensity, dtype=float),
            reference_ppm=float(config.get("reference_target_ppm", 0.0)),
            target_amp=float(config.get("reference_target_amp", 1.0)),
            window=float(config.get("reference_window", 0.2)),
        )
        fid = fid * reference_scale

    metadata = {
        "simulator": "spinforge_fid_simulator",
        "domain": "fid_first",
        "n_lines": int(len(lines)),
        "n_points": int(axes.n_points),
        "fs_hz": float(axes.fs_hz),
        "fs_ppm": float(axes.fs_ppm),
        "sf_mhz": float(axes.sf_mhz),
        "o1p_ppm": float(axes.o1p_ppm),
        "o1_hz": float(axes.o1_hz),
        "dt_s": float(axes.dt_s),
        "concentration_mode": concentration_mode,
        "reference_scale_factor": float(reference_scale),
        "fid_lines": [fid_line_to_metadata(line, amplitude_scale=reference_scale) for line in lines],
        "metabolites_used": [
            {"hmdb_id": str(h), "concentration": float(c)}
            for h, c in metabolites_with_conc
        ],
    }
    return axes, fid, np.asarray(intensity, dtype=float), lines, metadata


def write_fid_hdf5(
    hdf5_path: str | Path,
    spectrum_id: int,
    axes: FidAxes,
    fid: np.ndarray,
    intensity: np.ndarray,
    metadata: dict,
) -> None:
    path = Path(hdf5_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "a") as h5f:
        group_name = spectrum_group_name(spectrum_id)
        if group_name in h5f:
            del h5f[group_name]
        grp = h5f.create_group(group_name)
        grp.create_dataset("ppm", data=axes.ppm, compression="gzip")
        grp.create_dataset("freq_hz", data=axes.freq_hz, compression="gzip")
        grp.create_dataset("time_s", data=axes.time_s, compression="gzip")
        grp.create_dataset("intensity", data=intensity, compression="gzip")
        grp.create_dataset("fid_real", data=np.real(fid), compression="gzip")
        grp.create_dataset("fid_imag", data=np.imag(fid), compression="gzip")
        grp.attrs["metadata"] = json.dumps(metadata)


def _load_spinbase_from_config(config: dict) -> dict:
    spinbase_path = Path(str(config["spinbase_json_path"]))
    if not spinbase_path.is_absolute():
        spinbase_path = (REPO_ROOT / spinbase_path).resolve()
    spinbase_data = read_spinbase(str(spinbase_path))

    artifact_path_raw = config.get("artifact_spinbase_json_path")
    if artifact_path_raw:
        artifact_path = Path(str(artifact_path_raw))
        if not artifact_path.is_absolute():
            artifact_path = (REPO_ROOT / artifact_path).resolve()
        if artifact_path.is_file():
            spinbase_data = merge_spinbases(spinbase_data, read_spinbase(str(artifact_path)))
    return spinbase_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SpinForge spectra from synthetic FIDs.")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to SpinForge config.yaml")
    parser.add_argument("--output", default=None, help="Output HDF5 path")
    parser.add_argument("--metabolites-tsv", default=None, help="Optional metabolites TSV")
    parser.add_argument("--num-spectra", type=int, default=None, help="Override number of spectra")
    parser.add_argument("--seed", type=int, default=None, help="Override RNG seed")
    parser.add_argument("--standard-concentration", type=float, default=None, help="Override standard concentration")
    parser.add_argument("--reference-target-amp", type=float, default=None, help="Override reference target amplitude")
    parser.add_argument("--reference-scale-mode", choices=["height", "none"], default=None, help="Override reference scaling mode")
    args = parser.parse_args()

    config = read_config(args.config)
    # The ppm-domain simulator uses a very large reference target for ML-scale
    # height normalization.  FID-first spectra need an effective reference scale
    # because spinbase line amplitudes and concentration ranges otherwise make
    # metabolites much too large relative to TSP.
    config["standard_concentration"] = float(config.get("fid_standard_concentration", 15000.0))
    config["reference_scale_mode"] = str(config.get("fid_reference_scale_mode", "height"))
    config["reference_target_amp"] = float(config.get("fid_reference_target_amp", 1.0))
    if args.standard_concentration is not None:
        config["standard_concentration"] = float(args.standard_concentration)
    if args.reference_target_amp is not None:
        config["reference_target_amp"] = float(args.reference_target_amp)
    if args.reference_scale_mode is not None:
        config["reference_scale_mode"] = str(args.reference_scale_mode)
    seed = args.seed if args.seed is not None else config.get("seed_rng", None)
    rng = np.random.default_rng(seed)
    spinbase_data = _load_spinbase_from_config(config)

    output = args.output or str(Path(config.get("hdf5_output_path", str(DATA_ROOT / "outputs/csf_001.h5"))).with_name("csf_001_fid.h5"))
    metabolites_tsv = args.metabolites_tsv or config.get("metabolites_tsv_path")
    if metabolites_tsv is None:
        raise ValueError("No metabolites TSV provided")
    metabolites_path = Path(str(metabolites_tsv))
    if not metabolites_path.is_absolute():
        metabolites_path = (REPO_ROOT / metabolites_path).resolve()

    num_spectra = int(args.num_spectra if args.num_spectra is not None else config.get("num_spectra", 1))
    for spectrum_id in range(num_spectra):
        metabolites = read_metabolites_tsv(metabolites_path, rng)
        axes, fid, intensity, _lines, metadata = simulate_fid_spectrum(spinbase_data, metabolites, config, rng)
        metadata["spectrum_id"] = int(spectrum_id)
        write_fid_hdf5(output, spectrum_id, axes, fid, intensity, metadata)

    meta_path = Path(output).with_suffix(Path(output).suffix + ".metadata.json")
    meta_path.write_text(
        json.dumps(
            {
                "simulator": "spinforge_fid_simulator",
                "num_spectra": num_spectra,
                "output": str(output),
                "config": str(args.config),
                "seed_rng": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] wrote {num_spectra} FID-first spectrum(s) to {output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot SpinForge HDF5 spectrum with DeepPicker result and ground-truth peaks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from spinforge_h5 import find_spectrum_group, sorted_spectrum_keys
import plotly.graph_objects as go


def load_metadata(group: h5py.Group) -> dict[str, Any]:
    raw = group.attrs.get("metadata", "{}")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        data = json.loads(raw)
    except Exception:
        data = {}
    return data if isinstance(data, dict) else {}


def load_h5_spectrum(hdf5_path: Path, spectrum_id: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any], str]:
    with h5py.File(hdf5_path, "r") as h5f:
        groups = sorted_spectrum_keys(h5f)
        if not groups:
            raise ValueError(f"No spectrum groups found in {hdf5_path}")
        group_name = find_spectrum_group(h5f, spectrum_id)
        if group_name is None:
            raise KeyError(f"{spectrum_id} not found. Available: {', '.join(groups[:8])}")
        group = h5f[group_name]
        ppm = np.asarray(group["ppm"][:], dtype=float)
        intensity = np.asarray(group["intensity"][:], dtype=float)
        metadata = load_metadata(group)
    return ppm, intensity, metadata, group_name


def nearest_y(ppm: np.ndarray, intensity: np.ndarray, peak_ppm: np.ndarray) -> np.ndarray:
    if peak_ppm.size == 0:
        return np.asarray([], dtype=float)
    idx = np.abs(ppm[:, None] - peak_ppm[None, :]).argmin(axis=0)
    return intensity[idx]


def decimate_trace(ppm: np.ndarray, intensity: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    max_points = int(max_points)
    if max_points <= 0 or len(ppm) <= max_points:
        return ppm, intensity
    step = int(np.ceil(len(ppm) / max_points))
    return ppm[::step], intensity[::step]


def ground_truth_peaks_from_metadata(metadata: dict[str, Any]) -> np.ndarray:
    peaks = []
    for line in metadata.get("fid_lines") or []:
        try:
            peaks.append(float(line["position_ppm"]))
        except (KeyError, TypeError, ValueError):
            continue
    return np.asarray(peaks, dtype=float)


def load_deeppicker_spectrum(result_path: Path, spectrum_group: str) -> dict[str, Any]:
    data = json.loads(result_path.read_text(encoding="utf-8"))
    spectra = data.get("spectra") or []
    selected = None
    for spectrum in spectra:
        if spectrum.get("spectrum_id") == spectrum_group:
            selected = spectrum
            break
    if selected is None and spectra:
        selected = spectra[0]
    if selected is None:
        raise ValueError(f"No spectra found in {result_path}")
    return selected


def fitted_peak_positions(spectrum: dict[str, Any]) -> np.ndarray:
    params = spectrum.get("fit", {}).get("peak_params") or []
    peaks = []
    for item in params:
        try:
            peaks.append(float(item["position"]))
        except (KeyError, TypeError, ValueError):
            continue
    if peaks:
        return np.asarray(peaks, dtype=float)

    fitted = spectrum.get("fitted_peaks") or spectrum.get("picked_peaks") or []
    for item in fitted:
        try:
            peaks.append(float(item["X_PPM"]))
        except (KeyError, TypeError, ValueError):
            continue
    return np.asarray(peaks, dtype=float)


def load_raw_recon_json(spectrum: dict[str, Any]) -> dict[str, Any]:
    recon_path = spectrum.get("paths", {}).get("recon_json")
    if not recon_path:
        return {}
    path = Path(recon_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def individual_voigt_curves(spectrum: dict[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    raw_recon = load_raw_recon_json(spectrum)
    raw_curves = raw_recon.get("peaks_recon") or spectrum.get("fit", {}).get("peaks_recon") or []
    curves: list[tuple[np.ndarray, np.ndarray]] = []
    for curve in raw_curves:
        if not isinstance(curve, list):
            continue
        ppm = []
        intensity = []
        for row in curve:
            if isinstance(row, list) and len(row) >= 2:
                try:
                    ppm.append(float(row[0]))
                    intensity.append(float(row[1]))
                except (TypeError, ValueError):
                    continue
        if ppm:
            curves.append((np.asarray(ppm, dtype=float), np.asarray(intensity, dtype=float)))
    return curves


def filter_ppm_range(
    peak_ppm: np.ndarray,
    peak_y: np.ndarray,
    ppm_min: float | None,
    ppm_max: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    if peak_ppm.size == 0:
        return peak_ppm, peak_y
    mask = np.ones_like(peak_ppm, dtype=bool)
    if ppm_min is not None:
        mask &= peak_ppm >= float(ppm_min)
    if ppm_max is not None:
        mask &= peak_ppm <= float(ppm_max)
    return peak_ppm[mask], peak_y[mask]


def make_deeppicker_trace(
    voigt_curves: list[tuple[np.ndarray, np.ndarray]],
    peak_ppm: np.ndarray,
    peak_y: np.ndarray,
    ppm_min: float | None,
    ppm_max: float | None,
) -> go.Scatter:
    if voigt_curves:
        x_values: list[float | None] = []
        y_values: list[float | None] = []
        marker_sizes: list[float] = []
        visible_curves = 0
        for curve_ppm, curve_y in voigt_curves:
            mask = np.ones_like(curve_ppm, dtype=bool)
            if ppm_min is not None:
                mask &= curve_ppm >= ppm_min
            if ppm_max is not None:
                mask &= curve_ppm <= ppm_max
            curve_ppm = curve_ppm[mask]
            curve_y = curve_y[mask]
            if curve_ppm.size == 0:
                continue
            visible_curves += 1
            x_values.extend(float(x) for x in curve_ppm)
            y_values.extend(float(y) for y in curve_y)
            marker_sizes.extend([0.0] * len(curve_ppm))
            x_values.append(None)
            y_values.append(None)
            marker_sizes.append(0.0)
        for x, y in zip(peak_ppm, peak_y):
            x_values.extend([float(x), None])
            y_values.extend([float(y), None])
            marker_sizes.extend([8.0, 0.0])
        return go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines+markers",
            name=f"DeepPicker Voigt curves ({visible_curves}) + peaks ({len(peak_ppm)})",
            line={"color": "#d62728", "width": 1.4},
            marker={"color": "#d62728", "size": marker_sizes, "symbol": "x"},
            hovertemplate="ppm=%{x:.5f}<br>value=%{y:.4g}<extra>DeepPicker</extra>",
        )
    return go.Scatter(
        x=peak_ppm,
        y=peak_y,
        mode="markers",
        name=f"DeepPicker peaks ({len(peak_ppm)})",
        marker={"color": "#d62728", "size": 8, "symbol": "x"},
        hovertemplate="DeepPicker ppm=%{x:.5f}<br>intensity=%{y:.4g}<extra></extra>",
    )


def parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", required=True, help="Input SpinForge HDF5 file")
    parser.add_argument("--deeppicker-json", required=True, help="JSON produced by run_deeppicker_on_h5.py")
    parser.add_argument("--spectrum-id", default="0", help="Spectrum index or group name, e.g. 0 or spectrum_0000")
    parser.add_argument("--output", default=None, help="Output HTML path")
    parser.add_argument("--ppm-min", default=None, help="Optional lower ppm bound for markers/Voigt curves")
    parser.add_argument("--ppm-max", default=None, help="Optional upper ppm bound for markers/Voigt curves")
    parser.add_argument("--max-points", type=int, default=30000, help="Max observed-spectrum points to draw")
    args = parser.parse_args()

    hdf5_path = Path(args.hdf5)
    result_path = Path(args.deeppicker_json)
    output = Path(args.output) if args.output else result_path.with_suffix(".html")
    ppm_min = parse_optional_float(args.ppm_min)
    ppm_max = parse_optional_float(args.ppm_max)

    ppm, intensity, metadata, group_name = load_h5_spectrum(hdf5_path, args.spectrum_id)
    spectrum = load_deeppicker_spectrum(result_path, group_name)

    gt_ppm = ground_truth_peaks_from_metadata(metadata)
    gt_y = nearest_y(ppm, intensity, gt_ppm)
    gt_ppm, gt_y = filter_ppm_range(gt_ppm, gt_y, ppm_min, ppm_max)

    dp_ppm = fitted_peak_positions(spectrum)
    dp_y = nearest_y(ppm, intensity, dp_ppm)
    dp_ppm, dp_y = filter_ppm_range(dp_ppm, dp_y, ppm_min, ppm_max)

    voigt_curves = individual_voigt_curves(spectrum)

    plot_ppm, plot_intensity = decimate_trace(ppm, intensity, args.max_points)
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=plot_ppm,
            y=plot_intensity,
            mode="lines",
            name="FID-first spectrum",
            line={"color": "#1f77b4", "width": 1.4},
            hovertemplate="ppm=%{x:.5f}<br>intensity=%{y:.4g}<extra></extra>",
        )
    )
    fig.add_trace(make_deeppicker_trace(voigt_curves, dp_ppm, dp_y, ppm_min, ppm_max))
    fig.add_trace(
        go.Scattergl(
            x=gt_ppm,
            y=gt_y,
            mode="markers",
            name=f"Ground truth peaks ({len(gt_ppm)})",
            marker={"color": "#2ca02c", "size": 8, "symbol": "circle-open", "line": {"width": 1.5}},
            hovertemplate="GT ppm=%{x:.5f}<br>intensity=%{y:.4g}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{group_name}: spectrum + DeepPicker Voigt curves/peaks + GT peaks",
        template="plotly_white",
        xaxis={"title": "ppm", "autorange": "reversed"},
        yaxis={"title": "Intensity"},
        legend={"orientation": "h", "y": 1.02, "x": 0},
        margin={"l": 70, "r": 30, "t": 90, "b": 60},
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(output), include_plotlyjs="cdn")
    output.with_suffix(output.suffix + ".summary.json").write_text(
        json.dumps(
            {
                "spectrum_id": group_name,
                "deeppicker_status": spectrum.get("status"),
                "deeppicker_peak_count": int(len(dp_ppm)),
                "deeppicker_voigt_curve_count": int(len(voigt_curves)),
                "ground_truth_peak_count": int(len(gt_ppm)),
                "has_individual_voigt_curves": bool(len(voigt_curves)),
                "deeppicker_json": str(result_path),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[OK] wrote plot to {output}")
    print(f"[INFO] deeppicker_peaks={len(dp_ppm)} voigt_curves={len(voigt_curves)} ground_truth_peaks={len(gt_ppm)}")


if __name__ == "__main__":
    main()

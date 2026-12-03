#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot one simulated spectrum together with the individual Voigt sub-peaks
stored in metadata for that spectrum.

Inputs:
- HDF5 simulated dataset (spectrum_XXXX), or
- npy ppm/intensity + metadata json

This script reconstructs the ideal metabolite Voigt curves exactly the way
the simulator builds them from metadata: per-subpeak using shifted centers,
stored gamma/sigma and the metabolite `concentration` saved in metadata.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spinforge_simulator import voigt_profile


def _load_from_h5(path: Path, idx: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    try:
        import h5py
    except Exception as exc:
        raise RuntimeError("Brak biblioteki h5py. Zainstaluj h5py albo użyj trybu --ppm-npy/--intensity-npy/--metadata-json.") from exc

    key = f"spectrum_{idx:04d}"
    with h5py.File(path, "r") as h5f:
        if key not in h5f:
            raise ValueError(f"{key} nie istnieje w {path}")
        grp = h5f[key]
        ppm = np.asarray(grp["ppm"])
        intensity = np.asarray(grp["intensity"])
        raw_meta = grp.attrs.get("metadata")

    if raw_meta is None:
        raise ValueError("Brak atrybutu metadata w grupie widma.")
    if isinstance(raw_meta, bytes):
        raw_meta = raw_meta.decode("utf-8")
    metadata = json.loads(raw_meta)
    return ppm, intensity, metadata


def _load_from_files(ppm_npy: Path, intensity_npy: Path, metadata_json: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    ppm = np.load(ppm_npy)
    intensity = np.load(intensity_npy)
    metadata = json.loads(metadata_json.read_text(encoding="utf-8"))
    return ppm, intensity, metadata


def _flatten_signals(raw_signals: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_signals, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_signals:
        if isinstance(item, dict):
            out.append(item)
        elif isinstance(item, list):
            for sub in item:
                if isinstance(sub, dict):
                    out.append(sub)
    return out


def _subpeak_scale(signal: dict[str, Any], peak_idx: int) -> float | None:
    heights = signal.get("heights") or []
    positions = signal.get("positions") or []
    if peak_idx >= len(heights) or peak_idx >= len(positions):
        return None
    try:
        return float(signal.get("intensity", 1.0)) * float(heights[peak_idx])
    except (TypeError, ValueError):
        return None


def _metabolite_concentration_from_metadata(metabolite: dict[str, Any]) -> float:
    try:
        concentration = float(metabolite.get("concentration"))
        if np.isfinite(concentration):
            return concentration
    except (TypeError, ValueError):
        pass
    raise ValueError("Metadata does not contain a valid 'concentration' field for metabolite.")


def _mask_ppm(ppm: np.ndarray, ppm_min: float | None, ppm_max: float | None) -> np.ndarray:
    mask = np.ones_like(ppm, dtype=bool)
    if ppm_min is None and ppm_max is None:
        return mask
    lo = np.min(ppm) if ppm_min is None else float(ppm_min)
    hi = np.max(ppm) if ppm_max is None else float(ppm_max)
    lo, hi = (lo, hi) if lo <= hi else (hi, lo)
    return (ppm >= lo) & (ppm <= hi)


def _standard_components(
    ppm: np.ndarray,
    metadata: dict[str, Any],
) -> list[tuple[np.ndarray, str, float]]:
    standard_alias = str(metadata.get("standard_alias", "")).strip()
    if not standard_alias:
        return []
    try:
        standard_concentration = float(metadata.get("standard_concentration"))
    except (TypeError, ValueError):
        return []
    reference_scale_factor = float(metadata.get("reference_scale_factor", 1.0))
    std_signals = _flatten_signals(metadata.get("standard_signals"))
    if not std_signals:
        return []

    out: list[tuple[np.ndarray, str, float]] = []
    for sig_idx, sig in enumerate(std_signals, start=1):
        positions = [float(p) for p in (sig.get("positions") or [])]
        gamma = float(sig.get("gamma", 5e-4))
        sigma = float(sig.get("sigma", 2e-3))
        for peak_idx, center in enumerate(positions, start=1):
            peak_scale = _subpeak_scale(sig, peak_idx - 1)
            if peak_scale is None:
                continue
            amplitude = standard_concentration * peak_scale * reference_scale_factor
            curve = voigt_profile(ppm, center, amplitude, gamma, sigma)
            out.append((curve, f"{standard_alias} s{sig_idx} p{peak_idx}", center))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default=None, help="Plik HDF5 z widmami symulowanymi")
    ap.add_argument("--spectrum-index", type=int, default=0)
    ap.add_argument("--ppm-npy", default=None)
    ap.add_argument("--intensity-npy", default=None)
    ap.add_argument("--metadata-json", default=None)
    ap.add_argument("--max-components", type=int, default=40, help="Ile najsilniejszych krzywych Voigta pokazać")
    ap.add_argument("--ppm-min", type=float, default=None)
    ap.add_argument("--ppm-max", type=float, default=None)
    ap.add_argument("--output", default="simulated_voigt_fit.html")
    args = ap.parse_args()

    if args.h5:
        ppm, intensity, metadata = _load_from_h5(Path(args.h5), int(args.spectrum_index))
    else:
        if not (args.ppm_npy and args.intensity_npy and args.metadata_json):
            raise ValueError("Podaj --h5 LUB komplet: --ppm-npy --intensity-npy --metadata-json")
        ppm, intensity, metadata = _load_from_files(Path(args.ppm_npy), Path(args.intensity_npy), Path(args.metadata_json))

    metabolites = metadata.get("metabolites_used") or []
    reference_scale_factor = float(metadata.get("reference_scale_factor", 1.0))

    components: list[np.ndarray] = []
    labels: list[str] = []
    centers: list[float] = []

    for metab in metabolites:
        hmdb_id = str(metab.get("hmdb_id", "UNKNOWN"))
        name = str(metab.get("name", "")).strip()
        signals = _flatten_signals(metab.get("signals"))
        concentration = _metabolite_concentration_from_metadata(metab)

        for sig_idx, sig in enumerate(signals, start=1):
            positions = [float(p) for p in (sig.get("positions") or [])]
            if not positions:
                continue
            gamma = float(sig.get("gamma", 5e-4))
            sigma = float(sig.get("sigma", 2e-3))
            for peak_idx, center in enumerate(positions, start=1):
                peak_scale = _subpeak_scale(sig, peak_idx - 1)
                if peak_scale is None:
                    continue
                amplitude = concentration * peak_scale * reference_scale_factor
                curve = voigt_profile(ppm, center, amplitude, gamma, sigma)
                if not np.any(np.isfinite(curve)):
                    continue
                if np.max(np.abs(curve)) <= 0:
                    continue
                components.append(curve)
                centers.append(center)
                if name:
                    labels.append(f"{hmdb_id} ({name}) s{sig_idx} p{peak_idx}")
                else:
                    labels.append(f"{hmdb_id} s{sig_idx} p{peak_idx}")

    for curve, label, center in _standard_components(ppm, metadata):
        if not np.any(np.isfinite(curve)):
            continue
        if np.max(np.abs(curve)) <= 0:
            continue
        components.append(curve)
        labels.append(label)
        centers.append(center)

    if not components:
        raise ValueError("Brak komponentów Voigta w metadanych (metabolites_used/signals).")

    voigt_sum = np.sum(components, axis=0)

    mask = _mask_ppm(ppm, args.ppm_min, args.ppm_max)
    amplitudes = np.array([float(np.max(np.abs(c[mask]))) for c in components])
    order = np.argsort(amplitudes)[::-1]
    top_n = max(1, int(args.max_components))
    if args.ppm_min is not None or args.ppm_max is not None:
        keep = [idx for idx in order if mask[np.argmin(np.abs(ppm - centers[idx]))]][:top_n]
    else:
        keep = list(order[:top_n])

    residual = intensity - voigt_sum
    rms = float(np.sqrt(np.mean(residual[mask] * residual[mask])))

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.72, 0.28],
        subplot_titles=("Widmo i subpiki Voigta", "Residual: widmo - suma Voigt"),
    )
    fig.add_trace(
        go.Scatter(
            x=ppm[mask],
            y=intensity[mask],
            mode="lines",
            name="Widmo symulowane",
            line=dict(color="#111111", width=2.4),
        ),
        row=1,
        col=1,
    )
    for idx in keep:
        fig.add_trace(
            go.Scatter(
                x=ppm[mask],
                y=components[idx][mask],
                mode="lines",
                name=labels[idx],
                line=dict(width=1.1),
                opacity=0.45,
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=ppm[mask],
            y=residual[mask],
            mode="lines",
            name="Residual",
            line=dict(color="#374151", width=1.6),
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=f"Widmo symulowane oraz subpiki Voigta odtworzone z metadanych H5, RMS residual = {rms:.3e}",
        template="plotly_white",
        height=900,
        width=1300,
    )
    fig.update_xaxes(title_text="ppm", autorange="reversed", row=2, col=1)
    fig.update_yaxes(title_text="Intensity", row=1, col=1)
    fig.update_yaxes(title_text="Intensity", row=2, col=1)
    fig.write_html(args.output)
    print(f"[INFO] Wrote {args.output}")
    print(f"[INFO] Components total: {len(components)}, shown: {len(keep)}")
    print(f"[INFO] reference_scale_factor={reference_scale_factor}")


if __name__ == "__main__":
    main()

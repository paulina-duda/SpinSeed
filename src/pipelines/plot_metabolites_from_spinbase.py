#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot selected metabolites (from spinbase_csf_1h.json) as Voigt sums.
3 rows, 1 column: Creatine, L-Lysine, Creatinine.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spinforge_simulator import read_spinbase, voigt_profile


def _find_metabolite(spinbase: dict, name: str):
    name_l = name.strip().lower()
    for m in spinbase.get("metabolites", []):
        if str(m.get("name", "")).strip().lower() == name_l:
            return m
    return None


def _build_signal(x: np.ndarray, signal: dict, gamma: float, sigma: float) -> np.ndarray:
    positions = signal.get("positions", [])
    heights = signal.get("heights", [])
    base_intensity = float(signal.get("intensity", 1.0))
    if not positions:
        return np.zeros_like(x)
    if not heights:
        heights = [1.0] * len(positions)
    out = np.zeros_like(x, dtype=float)
    for pp, hh in zip(positions, heights):
        amp = float(hh) * base_intensity
        out += voigt_profile(x, float(pp), amp, gamma, sigma)
    return out


def _simulate_metabolite(x: np.ndarray, metab: dict, gamma: float, sigma: float) -> np.ndarray:
    signals = metab.get("signals", [])
    if not signals:
        return np.zeros_like(x)
    total = np.zeros_like(x, dtype=float)
    for sig in signals:
        total += _build_signal(x, sig, gamma, sigma)
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="src/config.yaml")
    ap.add_argument("--spinbase", default=None, help="Override spinbase JSON path")
    ap.add_argument("--output", default="metabolites_spinbase_plot.html")
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--ppm-pad", type=float, default=0.05, help="Pad around min/max ppm")
    ap.add_argument("--n-points", type=int, default=4000)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    spinbase_path = args.spinbase or cfg.get("spinbase_json_path")
    if not spinbase_path:
        raise ValueError("spinbase_json_path not set and --spinbase not provided.")
    spinbase = read_spinbase(spinbase_path)

    # use midpoints of config ranges if not provided
    if args.gamma is None or args.sigma is None:
        gr = cfg.get("gamma_range", [0.0003, 0.0006])
        sr = cfg.get("sigma_range", [0.0016, 0.0025])
        gamma = float(args.gamma) if args.gamma is not None else float(gr[0] + gr[1]) / 2.0
        sigma = float(args.sigma) if args.sigma is not None else float(sr[0] + sr[1]) / 2.0
    else:
        gamma = float(args.gamma)
        sigma = float(args.sigma)

    names = ["Creatine", "Creatinine", "L-Lysine"]
    mets = []
    for name in names:
        m = _find_metabolite(spinbase, name)
        if not m:
            raise ValueError(f"Metabolite not found in spinbase: {name}")
        mets.append(m)

    # ppm grid covering all selected signals
    all_pos = []
    for m in mets:
        for sig in m.get("signals", []):
            all_pos.extend(sig.get("positions", []))
    if not all_pos:
        raise ValueError("No positions found for selected metabolites.")
    ppm_min = min(all_pos) - float(args.ppm_pad)
    ppm_max = max(all_pos) + float(args.ppm_pad)
    ppm = np.linspace(ppm_max, ppm_min, int(args.n_points))  # reversed axis

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06)
    colors = ["#000000", "#000000", "#000000"]

    signals = []
    for m in mets:
        signals.append(_simulate_metabolite(ppm, m, gamma, sigma))
    y_max = max(float(np.max(y)) for y in signals) if signals else 1.0

    for i, (name, y) in enumerate(zip(names, signals), start=1):
        fig.add_trace(go.Scatter(x=ppm, y=y, mode="lines",
                                 line=dict(color=colors[i-1], width=2.2),
                                 name=name,
                                 showlegend=False), row=i, col=1)

    fig.update_xaxes(autorange="reversed", showgrid=False)
    fig.update_yaxes(showgrid=False, title_text="Intensity", range=[0, y_max], row=1, col=1)
    fig.update_yaxes(showgrid=False, title_text="Intensity", range=[0, y_max], row=2, col=1)
    fig.update_yaxes(showgrid=False, title_text="Intensity", range=[0, y_max], row=3, col=1)
    fig.update_xaxes(title_text="ppm", row=3, col=1)
    fig.update_layout(
        height=1000,
        width=1100,
        showlegend=False,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(t=40, b=60, l=70, r=20),
        title=dict(text="Creatine / L-Lysine / Creatinine (Voigt sums)", x=0.5, xanchor="center"),
        annotations=[
            dict(text="Creatine", x=0.01, xref="paper", y=0.97, yref="paper",
                 xanchor="left", yanchor="top", showarrow=False, font=dict(size=16, color="#000000")),
            dict(text="Creatinine", x=0.01, xref="paper", y=0.64, yref="paper",
                 xanchor="left", yanchor="top", showarrow=False, font=dict(size=16, color="#000000")),
            dict(text="L-Lysine", x=0.01, xref="paper", y=0.31, yref="paper",
                 xanchor="left", yanchor="top", showarrow=False, font=dict(size=16, color="#000000")),
        ],
    )
    fig.write_html(args.output)
    print(f"[INFO] Wrote {args.output}")


if __name__ == "__main__":
    main()

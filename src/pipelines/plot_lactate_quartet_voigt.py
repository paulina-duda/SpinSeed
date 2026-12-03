#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualize how a multiplet signal is formed as a sum of Voigt sub-peaks.
Example: lactate quartet around 4.1 ppm.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spinforge_simulator import voigt_profile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="lactate_quartet_voigt.html")
    ap.add_argument("--gamma", type=float, default=0.0005, help="Lorentz gamma (ppm)")
    ap.add_argument("--sigma", type=float, default=0.0025, help="Gaussian sigma (ppm)")
    ap.add_argument("--concentration", type=float, default=1.0, help="Scalar concentration for demo")
    args = ap.parse_args()

    # Lactate quartet example (from spinbase)
    positions = [4.084, 4.098, 4.111, 4.125]
    heights = [0.33432062199185486, 1.0, 0.985931136616068, 0.31840059237319507]
    base_intensity = 0.2629113176921942

    ppm = np.linspace(4.0, 4.2, 2000)
    gamma = float(args.gamma)
    sigma = float(args.sigma)
    conc = float(args.concentration)

    components = []
    for pos, hh in zip(positions, heights):
        amp = hh * conc * base_intensity
        components.append(voigt_profile(ppm, pos, amp, gamma, sigma))

    summed = np.sum(components, axis=0)
    cum = np.zeros_like(summed)
    cumulative = []
    for comp in components:
        cum = cum + comp
        cumulative.append(cum.copy())

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=(
            "1) Individual Voigt sub-peaks",
            "2) Cumulative sum (adding one peak at a time)",
            "3) Final summed quartet"
        ),
    )

    # 1) components
    colors = ["#5b8ff9", "#61d9a0", "#ff7f50", "#c084fc"]
    for i, comp in enumerate(components):
        fig.add_trace(
            go.Scatter(x=ppm, y=comp, mode="lines",
                       line=dict(color=colors[i % len(colors)], width=2),
                       name=f"peak {i+1}"),
            row=1, col=1,
        )

    # 2) cumulative
    for i, comp in enumerate(cumulative):
        fig.add_trace(
            go.Scatter(x=ppm, y=comp, mode="lines",
                       line=dict(color=colors[i % len(colors)], width=2),
                       name=f"sum {i+1}"),
            row=2, col=1,
        )

    # 3) final sum
    fig.add_trace(
        go.Scatter(x=ppm, y=summed, mode="lines",
                   line=dict(color="#1f2937", width=2.5),
                   name="sum"),
        row=3, col=1,
    )

    fig.update_xaxes(autorange="reversed", title_text="ppm", row=3, col=1)
    fig.update_yaxes(title_text="Intensity", row=1, col=1)
    fig.update_yaxes(title_text="Intensity", row=2, col=1)
    fig.update_yaxes(title_text="Intensity", row=3, col=1)
    fig.update_layout(
        height=900,
        width=1100,
        showlegend=False,
        paper_bgcolor="white",
        plot_bgcolor="white",
        title=dict(
            text=f"Lactate quartet – Voigt sum (gamma={gamma}, sigma={sigma})",
            x=0.5, xanchor="center"
        ),
    )
    fig.write_html(args.output)
    print(f"[INFO] Wrote {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preview N water-base curves from an HDF5 library into a single HTML plot.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinforge_paths import DATA_ROOT, expand_data_paths

import h5py
import plotly.graph_objs as go
from plotly.offline import plot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DATA_ROOT / "derived/water_library_aug.h5"))
    ap.add_argument("--output", default="water_preview.html")
    ap.add_argument("--num", type=int, default=10)
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.is_file():
        raise FileNotFoundError(in_path)

    traces = []
    with h5py.File(in_path, "r") as h5f:
        keys = sorted(k for k in h5f.keys() if k.startswith("water_"))[: max(args.num, 1)]
        for key in keys:
            grp = h5f[key]
            ppm = grp["ppm"][:]
            water = grp["water"][:]
            traces.append(go.Scatter(x=ppm, y=water, mode="lines", name=key))

    fig = go.Figure(traces)
    fig.update_layout(
        title=f"Water base preview ({len(traces)} traces)",
        xaxis_title="ppm",
        yaxis_title="Intensity",
        xaxis=dict(autorange="reversed"),
        template="plotly_white",
    )
    plot(fig, filename=str(args.output), auto_open=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experimental 1D spectra read the way the water library builder reads them.

A Bruker `pdata/1/1r` is scaled by 2**NC_proc on the axis given by OFFSET, SW_p,
SF and SI; a TopSpin text export carries LEFT, RIGHT and one value per line. Both
come back on an ascending ppm axis. `tsp_aligned` then moves the axis so the
tallest point within 0.2 ppm of 0 sits at 0 and scales that point to 1e6, as
`align_reference` in NMR-CSF `src/pipelines/water_modeling.py` did for the 23
experiments behind the first water library.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

TSP_WINDOW = 0.2
TSP_HEIGHT = 1e6


def read_procs(path: Path) -> dict:
    out = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        match = re.match(r"##\$(\w+)= ?(.*)", line)
        if match:
            out[match.group(1)] = match.group(2).strip()
    return out


def read_pdata(pdata: Path):
    pdata = Path(pdata)
    procs = read_procs(pdata / "procs")
    size = int(procs["SI"])
    dtype = ("<" if int(procs["BYTORDP"]) == 0 else ">") + ("i4" if int(procs["DTYPP"]) == 0 else "f8")
    y = np.fromfile(pdata / "1r", dtype=dtype).astype(float) * 2.0 ** int(procs["NC_proc"])
    ppm = float(procs["OFFSET"]) - np.arange(size) * float(procs["SW_p"]) / float(procs["SF"]) / size
    return ppm[::-1], y[::-1]


def read_text_export(path: Path):
    text = Path(path).read_text(errors="replace")
    left = float(re.search(r"LEFT = ([-+0-9.eE]+) ppm", text).group(1))
    right = float(re.search(r"RIGHT = ([-+0-9.eE]+) ppm", text).group(1))
    y = np.array([float(line) for line in text.splitlines() if line.strip() and not line.startswith("#")])
    return np.linspace(left, right, y.size)[::-1], y[::-1]


def find_experiments(root: Path) -> dict:
    """Map each experiment's title (Bruker) or file stem (text export) to (mode, path)."""
    found = {}
    for pdata in sorted(Path(root).rglob("pdata/1")):
        if (pdata / "1r").is_file() and (pdata / "title").is_file():
            title = pdata.joinpath("title").read_text(errors="replace").strip().splitlines()[0].strip()
            found[title] = ("pdata", pdata)
    for path in sorted(Path(root).rglob("*presat.txt")):
        found[path.stem] = ("txt", path)
    return found


def read_experiment(mode: str, path: Path):
    return read_pdata(path) if mode == "pdata" else read_text_export(path)


def source_files(mode: str, path: Path) -> list[Path]:
    """The files a reading depends on, for hashing."""
    path = Path(path)
    return [path / "1r", path / "procs", path / "title"] if mode == "pdata" else [path]


def tsp_aligned(ppm, y):
    """Axis moved so TSP sits at 0 and spectrum scaled so TSP is 1e6; also returns the scale."""
    near = np.abs(ppm) <= TSP_WINDOW
    top = int(np.argmax(np.where(near, y, -np.inf)))
    scale = TSP_HEIGHT / y[top]
    return ppm - ppm[top], y * scale, scale

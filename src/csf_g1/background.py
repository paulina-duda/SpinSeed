"""Background shapes of CSF-G1: restricted reading and the established ASLS extraction.

Reading goes through the registry only: a caller names sources, their file list is
checked against the registry before any file is opened, and nothing is globbed. Text
exports use the exclusive right edge their header implies (RIGHT = OFFSET - SW, one step
past the last point, identical to the B-series Bruker axis), as the realism
measurements did; the csf_c3 builder spread the points over LEFT..RIGHT instead.

The curve is the established one (src/pipelines/build_water_shape_library.py, METHOD:
ASLS p 0.005, 10 iterations, lam 1e5 in 4.2-5.5 ppm and 1e8 outside, edge blending and
the glucose bridge at 5.23 ppm) on the G1 generation axis. Amplitude statistics follow
D11: reference heights and the ratio range come from the train sources only.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

from csf_g1 import registry

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pipelines.build_water_shape_library import ANCHOR_WINDOW, GAIN_TRANSITIONS, METHOD, extract_curve  # noqa: E402
from processing.experimental_spectra import read_pdata, tsp_aligned  # noqa: E402
from processing.signal_level import LEVEL_MARGIN, LEVEL_SIGNALS, signal_heights, signal_level  # noqa: E402


def read_text_export_exclusive(path: Path) -> tuple[np.ndarray, np.ndarray]:
    text = Path(path).read_text(errors="replace")
    left = float(re.search(r"LEFT = ([-+0-9.eE]+) ppm", text).group(1))
    right = float(re.search(r"RIGHT = ([-+0-9.eE]+) ppm", text).group(1))
    size = int(re.search(r"SIZE = (\d+)", text).group(1))
    y = np.array([float(line) for line in text.splitlines() if line.strip() and not line.startswith("#")])
    if y.size != size:
        raise ValueError(f"{path}: {y.size} values, header says {size}")
    ppm = left - (left - right) / size * np.arange(size)
    return ppm[::-1].copy(), y[::-1].copy()


def read_source(source_id: str) -> dict:
    """One registered source, read and TSP-aligned as the established builder aligns it."""
    src = registry.by_id()[source_id]
    files = registry.source_files(src)
    registry.check_restricted(files)
    hashes = {str(p): registry.sha256_file(p) for p in files}
    if src["mode"] == "pdata":
        raw_ppm, raw = read_pdata(Path(src["path"]))
    else:
        raw_ppm, raw = read_text_export_exclusive(Path(src["path"]))
    ppm, y, scale = tsp_aligned(raw_ppm, raw)
    return {"source": source_id, "series": src["series"], "role": src["role"], "ppm_raw": raw_ppm,
            "ppm": ppm, "y": y, "scale_factor": float(scale), "files": hashes,
            "tsp_shift_ppm": float(raw_ppm[np.argmax(np.where(np.abs(raw_ppm) <= 0.2, raw, -np.inf))])}


def curve(spectrum: dict, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The established ASLS curve: on the source's grid and on `axis`."""
    native, on_axis = extract_curve(spectrum["ppm"], spectrum["y"], axis)
    return native, on_axis


def native_coverage(spectrum: dict, axis: np.ndarray) -> dict:
    lo, hi = float(spectrum["ppm"].min()), float(spectrum["ppm"].max())
    return {"native_ppm": [lo, hi], "axis_ppm": [float(axis.min()), float(axis.max())],
            "covered": bool(lo <= axis.min() and hi >= axis.max()), "margin_low": float(axis.min() - lo),
            "margin_high": float(hi - axis.max())}


def amplitude_statistics(rows: list[dict]) -> dict:
    """D11: reference heights (median per level signal) and ratio range from the train rows only."""
    train = [r for r in rows if r["role"] == "train"]
    reference = {name: float(np.median([r["heights"][name] for r in train])) for name in LEVEL_SIGNALS}
    for r in rows:
        r["level"] = signal_level(r["heights"], reference)
        r["ratio"] = r["anchor"] / r["level"]
    ratios = [r["ratio"] for r in train]
    return {"reference_heights": reference, "ratio_range": [float(min(ratios)), float(max(ratios))],
            "statistics_sources": [r["source"] for r in train], "estimators": {
                "reference_heights": "median over the train sources of each level-signal height",
                "ratio_range": "min-max over the train sources of anchor / level"},
            "anchor_window_ppm": list(ANCHOR_WINDOW), "level_signals_ppm": {k: list(v) for k, v in LEVEL_SIGNALS.items()},
            "level_margin_ppm": LEVEL_MARGIN, "gain_transitions_ppm": [list(t) for t in GAIN_TRANSITIONS],
            "mode": "signal_level"}


def window(ppm, low, high):
    return (ppm >= low) & (ppm <= high)


def anchor_value(axis: np.ndarray, curve_on_axis: np.ndarray) -> float:
    return float(np.median(curve_on_axis[window(axis, *ANCHOR_WINDOW)]))


__all__ = ["METHOD", "read_source", "curve", "native_coverage", "amplitude_statistics", "anchor_value",
           "signal_heights", "read_text_export_exclusive"]

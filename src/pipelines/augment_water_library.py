#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Augment water-base library with gentle perturbations that preserve shape.

Creates a new HDF5 with N water curves based on an input library.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spinforge_paths import DATA_ROOT, expand_data_paths

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from processing.baseline_augment import smooth_warp_curve


def load_water_entries(h5_path: Path) -> list[dict]:
    entries: list[dict] = []
    with h5py.File(h5_path, "r") as h5f:
        keys = sorted(k for k in h5f.keys() if k.startswith("water_"))
        for key in keys:
            grp = h5f[key]
            if not isinstance(grp, h5py.Group):
                continue
            meta = {}
            meta_raw = grp.attrs.get("metadata", "{}")
            if isinstance(meta_raw, (bytes, str)):
                try:
                    meta = json.loads(meta_raw)
                except Exception:
                    meta = {}
            entries.append(
                {
                    "id": key,
                    "ppm": grp["ppm"][:],
                    "water": grp["water"][:],
                    "metadata": meta,
                }
            )
    return entries


def augment_curve(ppm: np.ndarray,
                  curve: np.ndarray,
                  rng: np.random.Generator,
                  scale_range: tuple[float, float],
                  warp_strength: float,
                  warp_knots: int,
                  noise_frac: float,
                  offset_frac: float,
                  tilt_frac: float) -> tuple[np.ndarray, dict]:
    y = np.asarray(curve, dtype=float).copy()
    peak = float(np.max(np.abs(y))) if y.size else 1.0
    if peak <= 0:
        peak = 1.0

    scale = rng.uniform(scale_range[0], scale_range[1]) if scale_range else 1.0
    y *= scale

    if warp_strength > 0 and warp_knots >= 3:
        warp = smooth_warp_curve(ppm, warp_strength, warp_knots, rng)
        y *= warp
    else:
        warp = np.ones_like(y)

    if tilt_frac > 0:
        x = ppm - float(np.mean(ppm))
        span = float(np.max(ppm) - np.min(ppm)) if ppm.size else 1.0
        slope = rng.uniform(-tilt_frac, tilt_frac) / max(span, 1e-9)
        y = y * (1.0 + slope * x)
    else:
        slope = 0.0

    offset = 0.0
    if offset_frac > 0:
        offset = float(rng.normal(0.0, offset_frac * peak))
        y = y + offset

    noise_sigma = 0.0
    if noise_frac > 0:
        noise_sigma = float(noise_frac * peak)
        y = y + rng.normal(0.0, noise_sigma, size=y.shape)

    meta = {
        "aug_scale": float(scale),
        "aug_warp_strength": float(warp_strength),
        "aug_warp_knots": int(warp_knots),
        "aug_noise_sigma": float(noise_sigma),
        "aug_offset": float(offset),
        "aug_tilt_slope": float(slope),
    }
    return y, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DATA_ROOT / "derived/water_library.h5"))
    ap.add_argument("--output", default=str(DATA_ROOT / "derived/water_library_aug.h5"))
    ap.add_argument("--num", type=int, default=200)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--include-original", action="store_true", default=True)
    ap.add_argument("--scale-min", type=float, default=0.98)
    ap.add_argument("--scale-max", type=float, default=1.02)
    ap.add_argument("--warp-strength", type=float, default=0.01)
    ap.add_argument("--warp-knots", type=int, default=6)
    ap.add_argument("--noise-frac", type=float, default=1e-4)
    ap.add_argument("--offset-frac", type=float, default=2e-4)
    ap.add_argument("--tilt-frac", type=float, default=2e-4)
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.is_file():
        raise FileNotFoundError(in_path)

    entries = load_water_entries(in_path)
    if not entries:
        raise ValueError("No water entries found in input library.")

    rng = np.random.default_rng(args.seed)
    out_entries: list[dict] = []
    if args.include_original:
        for entry in entries:
            out_entries.append(
                {
                    "ppm": entry["ppm"],
                    "water": entry["water"],
                    "metadata": {
                        **(entry.get("metadata") or {}),
                        "source_id": entry["id"],
                        "augmented": False,
                    },
                }
            )

    target = max(int(args.num), 1)
    while len(out_entries) < target:
        entry = entries[rng.integers(len(entries))]
        ppm = entry["ppm"]
        water = entry["water"]
        augmented, meta = augment_curve(
            ppm,
            water,
            rng,
            scale_range=(args.scale_min, args.scale_max),
            warp_strength=args.warp_strength,
            warp_knots=args.warp_knots,
            noise_frac=args.noise_frac,
            offset_frac=args.offset_frac,
            tilt_frac=args.tilt_frac,
        )
        out_entries.append(
            {
                "ppm": ppm,
                "water": augmented,
                "metadata": {
                    **(entry.get("metadata") or {}),
                    **meta,
                    "source_id": entry["id"],
                    "augmented": True,
                },
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as h5f:
        for idx, entry in enumerate(out_entries[:target]):
            grp = h5f.create_group(f"water_{idx:04d}")
            grp.create_dataset("ppm", data=entry["ppm"], compression="gzip")
            grp.create_dataset("water", data=entry["water"], compression="gzip")
            grp.attrs["metadata"] = json.dumps(entry["metadata"])
        all_water = np.stack([e["water"] for e in out_entries[:target]], axis=0)
        h5f.create_dataset("water_mean", data=np.mean(all_water, axis=0), compression="gzip")
        h5f.create_dataset("ppm", data=out_entries[0]["ppm"], compression="gzip")

    print(f"Wrote {min(target, len(out_entries))} water curves to {out_path}")


if __name__ == "__main__":
    main()

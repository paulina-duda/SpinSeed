#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export HDF5 spectra (from spinforge_simulator.py) to JSON for the web app.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_h5", help="Path to HDF5 produced by spinforge_simulator.py")
    ap.add_argument("output_json", help="Output JSON path")
    ap.add_argument("--max-spectra", type=int, default=None, help="Limit number of spectra exported")
    ap.add_argument("--downsample", type=int, default=1, help="Keep every Nth point (reduces size)")
    args = ap.parse_args()

    in_path = Path(args.input_h5)
    out_path = Path(args.output_json)
    if not in_path.is_file():
        raise FileNotFoundError(in_path)

    spectra = []
    with h5py.File(in_path, "r") as h5f:
        keys = sorted(k for k in h5f.keys() if k.startswith("spectrum_"))
        if args.max_spectra is not None:
            keys = keys[: args.max_spectra]
        step = max(1, int(args.downsample))
        for key in keys:
            grp = h5f[key]
            ppm = grp["ppm"][::step].tolist()
            intensity = grp["intensity"][::step].tolist()
            water = None
            if "water" in grp:
                water = grp["water"][::step].tolist()
            meta_raw = grp.attrs.get("metadata", "{}")
            try:
                metadata = json.loads(meta_raw)
            except Exception:
                metadata = {}
            spectra.append(
                {
                    "id": key,
                    "ppm": ppm,
                    "intensity": intensity,
                    "water": water,
                    "metadata": metadata,
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"spectra": spectra}, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(spectra)} spectra to {out_path}")


if __name__ == "__main__":
    main()

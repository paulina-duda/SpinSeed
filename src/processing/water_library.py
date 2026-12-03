#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path

import h5py


def load_water_library(hdf5_path: str) -> list[dict]:
    path = Path(hdf5_path)
    if not path.is_file():
        raise FileNotFoundError(f"water library file not found at {path}")
    entries: list[dict] = []
    with h5py.File(path, "r") as h5f:
        keys = sorted(k for k in h5f.keys() if k.startswith("water_"))
        for key in keys:
            grp = h5f[key]
            if not isinstance(grp, h5py.Group):
                continue
            metadata = {}
            meta_raw = grp.attrs.get("metadata")
            if isinstance(meta_raw, (bytes, str)):
                try:
                    metadata = json.loads(meta_raw)
                except Exception:
                    metadata = {}
            entries.append(
                {
                    "id": key,
                    "ppm": grp["ppm"][:],
                    "water": grp["water"][:],
                    "metadata": metadata,
                }
            )
    return entries


def load_water_library_metadata(hdf5_path: str) -> dict:
    """The library-wide `library_metadata` attribute, or {} for a library without one."""
    path = Path(hdf5_path)
    if not path.is_file():
        raise FileNotFoundError(f"water library file not found at {path}")
    with h5py.File(path, "r") as h5f:
        raw = h5f.attrs.get("library_metadata")
    if raw is None:
        return {}
    return json.loads(raw.decode() if isinstance(raw, bytes) else raw)

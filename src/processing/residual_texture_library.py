"""Reader for experimental residual-texture libraries used as unlabeled nuisance."""

from __future__ import annotations

import json
from pathlib import Path

import h5py


def load_residual_texture_library(hdf5_path: str) -> list[dict]:
    path = Path(hdf5_path)
    if not path.is_file():
        raise FileNotFoundError(f"residual texture library file not found at {path}")
    entries: list[dict] = []
    with h5py.File(path, "r") as h5f:
        for key in sorted(name for name in h5f if name.startswith("texture_")):
            group = h5f[key]
            raw_metadata = group.attrs.get("metadata", "{}")
            if isinstance(raw_metadata, bytes):
                raw_metadata = raw_metadata.decode("utf-8")
            try:
                metadata = json.loads(str(raw_metadata))
            except json.JSONDecodeError:
                metadata = {}
            entries.append(
                {
                    "id": key,
                    "ppm": group["ppm"][:],
                    "texture": group["texture"][:],
                    "metadata": metadata if isinstance(metadata, dict) else {},
                }
            )
    return entries

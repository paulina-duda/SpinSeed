#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import h5py


def load_baseline_library(hdf5_path: str):
    entries = []
    with h5py.File(hdf5_path, "r") as h5f:
        for key in sorted(h5f.keys()):
            grp = h5f[key]
            entries.append(
                {
                    "id": key,
                    "ppm": grp["ppm"][:],
                    "baseline": grp["baseline"][:],
                    "metadata": json.loads(grp.attrs.get("metadata", "{}")),
                }
            )
    return entries

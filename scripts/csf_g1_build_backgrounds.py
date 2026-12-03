#!/usr/bin/env python3
"""Build the CSF-G1 background library: one ASLS curve for each of the 15 allowed sources.

Method: the established extraction (src/pipelines/build_water_shape_library.py METHOD)
on the G1 generation axis [-0.6, 10.2] ppm, 27001 points, which lies inside every
source's native axis, so no curve is extrapolated (coverage recorded per source). Reads
go through the registry only (src/csf_g1/background.py). Amplitude statistics follow D11:
reference heights and the ratio range from the nine train sources, applied to every role.
The D4 measurement (scripts/csf_g1_d4_tails.py) is recorded beside it as the known
sensitivity of these curves to line tails; this script does not change the curves by it.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import background, registry  # noqa: E402
from spinforge_paths import DATA_ROOT  # noqa: E402
from spinforge_provenance import code_provenance, environment_versions  # noqa: E402

AXIS = (-0.6, 10.2, 27001)
OUT = DATA_ROOT / "derived/csf_g1_r1/background/csf_g1_backgrounds_r1.h5"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists; use --overwrite deliberately")
    registry.validate()
    axis = np.linspace(*AXIS)
    rows = []
    for src in registry.sources():
        spec = background.read_source(src["canonical_source_id"])
        _, curve = background.curve(spec, axis)
        rows.append({"source": src["canonical_source_id"], "title": src["title"], "series": src["series"],
                     "role": src["role"], "mode": src["mode"], "path": src["path"], "files": spec["files"],
                     "scale_factor": spec["scale_factor"], "tsp_shift_ppm": spec["tsp_shift_ppm"],
                     "coverage": background.native_coverage(spec, axis), "curve": curve,
                     "anchor": background.anchor_value(axis, curve), "heights": background.signal_heights(spec["ppm"], spec["y"])})
        print(src["canonical_source_id"], "covered", rows[-1]["coverage"]["covered"], "anchor %.1f" % rows[-1]["anchor"], flush=True)
    if not all(r["coverage"]["covered"] for r in rows):
        raise SystemExit("a source does not cover the generation axis natively")
    amplitude = background.amplitude_statistics(rows)
    meta = {"kind": "water_shapes", "version": "csf_g1_r1", "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "method": background.METHOD, "axis_ppm": list(AXIS), "amplitude": amplitude,
            "registry": registry.sources(), "excluded": registry.EXCLUDED,
            "txt_axis": "exclusive right edge (RIGHT = OFFSET - SW), see src/csf_g1/background.py",
            "d4": "derived/csf_g1_r1/d4/d4.json (tail sensitivity of these curves; method unchanged by it)",
            "code": code_provenance(ROOT), "environment": environment_versions()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    with h5py.File(partial, "w") as h5:
        h5.attrs["library_metadata"] = json.dumps(meta)
        for i, r in enumerate(rows):
            g = h5.create_group(f"water_{i:04d}")
            g.create_dataset("ppm", data=axis, compression="gzip")
            g.create_dataset("water", data=r["curve"], compression="gzip")
            g.attrs["metadata"] = json.dumps({k: v for k, v in r.items() if k != "curve"} | {"augmented": False,
                                                                                             "method": background.METHOD["name"]})
    partial.replace(args.output)
    print(json.dumps(amplitude, indent=1))
    for r in rows:
        print(f"{r['source']:11s} {r['role']:10s} anchor {r['anchor']:9.1f} level {r['level']:.3f} ratio {r['ratio']:9.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

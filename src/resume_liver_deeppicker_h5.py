#!/usr/bin/env python3
"""Resume and compact DeepPicker results for an existing liver HDF5 file.

Completed raw spectrum directories are reused. Missing spectra are processed,
and every compact result is embedded immediately into the HDF5 metadata.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_deeppicker_on_h5 import DEFAULT_DEEP_BUILD, run_deeppicker_h5_streaming  # noqa: E402


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--spectra", default="all", help="'all' or the first N spectra")
    parser.add_argument("--output", type=Path, default=None, help="Small manifest JSON; compact results live in HDF5")
    parser.add_argument("--workdir", type=Path, default=None, help="Existing/new per-spectrum DeepPicker directory")
    parser.add_argument("--deep-build", type=Path, default=DEFAULT_DEEP_BUILD)
    parser.add_argument("--scale", type=float, default=5.5)
    parser.add_argument("--scale2", type=float, default=3.0)
    parser.add_argument("--model", type=int, default=2)
    parser.add_argument("--maxround", type=int, default=50)
    parser.add_argument("--combine", type=float, default=0.01)
    parser.add_argument("--flush-every", type=int, default=1)
    parser.add_argument("--keep-raw-files", action="store_true")
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    hdf5_path = resolve(cli.hdf5)
    output = resolve(cli.output) if cli.output else hdf5_path.with_suffix(hdf5_path.suffix + ".deeppicker.json")
    workdir = resolve(cli.workdir) if cli.workdir else hdf5_path.with_suffix(hdf5_path.suffix + ".deeppicker")
    args = argparse.Namespace(
        hdf5=str(hdf5_path),
        spectra=str(cli.spectra),
        output=str(output),
        workdir=str(workdir),
        deep_build=str(resolve(cli.deep_build)),
        scale=float(cli.scale),
        scale2=float(cli.scale2),
        model=int(cli.model),
        interp_step=1.0,
        negative=False,
        fit_method="voigt",
        maxround=int(cli.maxround),
        combine=float(cli.combine),
        individual=False,
        remove_failed=True,
        max_fit_to_local_height=5.0,
        intensity_scale=1.0,
        resume_existing=True,
        flush_every=max(1, int(cli.flush_every)),
        prune_raw_recon=not bool(cli.keep_raw_files),
        prune_input_txt=not bool(cli.keep_raw_files),
    )
    result = run_deeppicker_h5_streaming(args, embed_hdf5=True)
    summary = result["summary"]
    print(
        f"[OK] DeepPicker complete: ok={summary['ok']}/{summary['requested']} "
        f"executed={summary['executed']} resumed_raw={summary['resumed_raw']} "
        f"resumed_embedded={summary['resumed_embedded']}"
    )
    print(f"[OK] compact results embedded in {hdf5_path}")
    print(f"[OK] manifest: {output}")


if __name__ == "__main__":
    main()

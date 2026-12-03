#!/usr/bin/env python3
"""Export one simulated 1D spectrum as a minimal Bruker 1r/procs folder."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from spinforge_h5 import (find_spectrum_group, sorted_spectrum_keys,
                          spectrum_group_name)


INT32_MAX = np.iinfo(np.int32).max


def load_hdf5_spectrum(path: Path, spectrum_id: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "Reading HDF5 input requires h5py. Install it or use the .npy input mode."
        ) from exc

    with h5py.File(path, "r") as h5f:
        group_name = find_spectrum_group(h5f, spectrum_id)
        if group_name is None:
            group_name = spectrum_group_name(spectrum_id)
            available = sorted_spectrum_keys(h5f)
            preview = ", ".join(available[:5]) or "none"
            raise KeyError(
                f"Group {group_name!r} not found in {path}. "
                f"Available spectrum groups: {preview}"
            )
        group = h5f[group_name]
        return np.asarray(group["ppm"]), np.asarray(group["intensity"])


def load_npy_spectrum(ppm_path: Path, intensity_path: Path) -> tuple[np.ndarray, np.ndarray]:
    return np.load(ppm_path), np.load(intensity_path)


def prepare_spectrum(
    ppm: np.ndarray,
    intensity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    ppm = np.asarray(ppm, dtype=np.float64).squeeze()
    intensity = np.asarray(intensity, dtype=np.float64).squeeze()

    if ppm.ndim != 1 or intensity.ndim != 1:
        raise ValueError("PPM and intensity arrays must be one-dimensional.")
    if ppm.size != intensity.size:
        raise ValueError(
            f"PPM and intensity lengths differ: {ppm.size} versus {intensity.size}."
        )
    if ppm.size < 2:
        raise ValueError("At least two spectrum points are required.")
    if not np.all(np.isfinite(ppm)) or not np.all(np.isfinite(intensity)):
        raise ValueError("PPM and intensity arrays must contain only finite values.")

    differences = np.diff(ppm)
    if np.all(differences > 0):
        ppm = ppm[::-1]
        intensity = intensity[::-1]
        differences = np.diff(ppm)
    elif not np.all(differences < 0):
        raise ValueError("The PPM axis must be strictly monotonic.")

    ppm_step = float(np.median(np.abs(differences)))
    tolerance = max(ppm_step * 1e-5, 1e-12)
    if not np.allclose(np.abs(differences), ppm_step, rtol=1e-5, atol=tolerance):
        raise ValueError("The PPM axis must be uniformly spaced for Bruker export.")

    return ppm, intensity, ppm_step


def encode_int32(intensity: np.ndarray) -> tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(intensity)))
    if max_abs == 0.0:
        return np.zeros(intensity.shape, dtype=np.int32), 1.0

    scale = min(1.0, (INT32_MAX * 0.95) / max_abs)
    encoded = np.rint(intensity * scale).astype(np.int32)
    return encoded, scale


def make_procs(
    *,
    size: int,
    sf_mhz: float,
    sw_hz: float,
    offset_ppm: float,
    title: str,
) -> str:
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    return f"""##TITLE= {title}
##JCAMPDX= 5.00
##DATATYPE= Parameter Values
##ORIGIN= SpinForge
##OWNER= SpinForge
$$ Generated {timestamp}
##$BYTORDP= 0
##$DTYPP= 0
##$FTSIZE= {size}
##$NC_proc= 0
##$OFFSET= {offset_ppm:.15g}
##$SF= {sf_mhz:.15g}
##$SI= {size}
##$STSI= {size}
##$STSR= 0
##$SW_p= {sw_hz:.15g}
##$TDeff= {size}
##END=
"""


def export_bruker_pdata(
    ppm: np.ndarray,
    intensity: np.ndarray,
    output_dir: Path,
    sf_mhz: float,
    title: str,
    overwrite: bool = False,
) -> tuple[Path, float]:
    if sf_mhz <= 0:
        raise ValueError("SF must be greater than zero.")

    ppm, intensity, ppm_step = prepare_spectrum(ppm, intensity)
    encoded, amplitude_scale = encode_int32(intensity)

    output_dir = output_dir.resolve()
    generated_files = [
        output_dir / "1r",
        output_dir / "procs",
        output_dir / "title",
    ]
    existing = [path for path in generated_files if path.exists()]
    if existing and not overwrite:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Output files already exist: {names}. Use --overwrite.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        obsolete_proc = output_dir / "proc"
        if obsolete_proc.exists():
            obsolete_proc.unlink()
    (output_dir / "1r").write_bytes(encoded.astype("<i4", copy=False).tobytes())

    sw_hz = ppm_step * sf_mhz * ppm.size
    procs = make_procs(
        size=ppm.size,
        sf_mhz=sf_mhz,
        sw_hz=sw_hz,
        offset_ppm=float(ppm[0]),
        title=title,
    )
    (output_dir / "procs").write_text(procs, encoding="ascii")
    (output_dir / "title").write_text(f"{title}\n", encoding="utf-8")
    return output_dir, amplitude_scale


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export one SpinForge spectrum as a folder containing 1r and procs."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hdf5", type=Path, help="SpinForge HDF5 file.")
    source.add_argument("--ppm-npy", type=Path, help="PPM-axis .npy file.")
    parser.add_argument(
        "--intensity-npy",
        type=Path,
        help="Intensity .npy file; required with --ppm-npy.",
    )
    parser.add_argument(
        "--spectrum-id",
        type=int,
        default=0,
        help="Spectrum number in HDF5 (default: 0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory in which 1r, procs and title will be written.",
    )
    parser.add_argument("--sf", type=float, required=True, help="Spectrometer frequency in MHz.")
    parser.add_argument("--title", default="SpinForge simulated spectrum")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.hdf5 is not None:
        if args.intensity_npy is not None:
            raise ValueError("--intensity-npy cannot be used with --hdf5.")
        ppm, intensity = load_hdf5_spectrum(args.hdf5, args.spectrum_id)
    else:
        if args.intensity_npy is None:
            raise ValueError("--intensity-npy is required with --ppm-npy.")
        ppm, intensity = load_npy_spectrum(args.ppm_npy, args.intensity_npy)

    output_dir, amplitude_scale = export_bruker_pdata(
        ppm=ppm,
        intensity=intensity,
        output_dir=args.output,
        sf_mhz=args.sf,
        title=args.title,
        overwrite=args.overwrite,
    )
    print(f"Written Bruker processed spectrum: {output_dir}")
    print(f"Points: {ppm.size}; SF: {args.sf:.9g} MHz")
    if amplitude_scale != 1.0:
        print(f"Intensity was multiplied by {amplitude_scale:.9g} to fit int32.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Noise fixture of CSF-G2: seeds and realisations for a compatibility test of another implementation.

Algorithm (src/csf_g1/noise.py, unchanged in G2): a record's noise stream is
numpy.random.default_rng(SeedSequence([seed, index, 7, RECIPE_TAG])) (PCG64). It draws
16384 standard normal values for the real part, then 16384 for the imaginary part of a white
complex FID; multiplies by exp(-pi LB t), LB 0.5 Hz, t = k / SW, SW 5506.60792951542 Hz;
zero-fills to 65536 points (x4), takes numpy.fft.fft, fftshift and the real part (ascending
frequency); places it on the source series' grid, ppm_k = OFFSET - SW/SF/65536 (65535 - k);
interpolates linearly onto the generation axis [-0.6, 10.2] ppm (27001 points); and scales
it by sigma_target / expected_sd, where expected_sd is the analytic SD of the interpolated
unit noise from the window alone and sigma_target = r x Rop_clean.

Output (default derived/csf_g2/noise_fixture/): csf_g2_noise_fixture_v1.npz with, per case,
the FID draws, the unit spectrum on the source grid and the scaled noise on the axis, and
csf_g2_noise_fixture_v1.json describing the cases, the scalars and the sha256 of every array.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csf_g1 import noise  # noqa: E402
from csf_g2 import RECIPE_TAG, generate  # noqa: E402
from spinforge_paths import DATA_ROOT, expand_data_paths  # noqa: E402
from spinforge_provenance import code_provenance  # noqa: E402

CASES = [  # role seed, record index, series of the row, sigma_target
    (42, 0, "2xx", 1.0), (42, 1, "TXT", 1.0), (43, 0, "TXT", 37.5),
    (44, 0, "B100ul", 1.0), (44, 7, "2xx", 52.25), (45, 3, "B100ul", 1.0),
]


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "src/config_csf_g2_r1.yaml")
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "derived/csf_g2/noise_fixture")
    args = parser.parse_args()
    cfg = expand_data_paths(yaml.safe_load(args.config.read_text()))
    axis = np.linspace(cfg["axis"]["ppm_min"], cfg["axis"]["ppm_max"], cfg["axis"]["n_points"])
    arrays, cases = {}, []
    for k, (seed, index, series, sigma) in enumerate(CASES):
        acq = cfg["acquisition"][series]
        spec = generate.seed_spec(seed, index, "noise")
        rng = np.random.default_rng(np.random.SeedSequence(spec))
        re, im = rng.standard_normal(noise.TD_COMPLEX), rng.standard_normal(noise.TD_COMPLEX)
        unit = np.fft.fftshift(np.fft.fft((re + 1j * im) * noise.WINDOW, n=noise.SI)).real
        grid = noise.spectral_grid(acq["offset_ppm"], acq["sf_mhz"])
        final, meta = noise.record_noise(np.random.default_rng(np.random.SeedSequence(spec)), axis, acq["offset_ppm"],
                                         acq["sf_mhz"], sigma)
        sd0 = noise.expected_sd(grid, axis)
        if np.max(np.abs(final - np.interp(axis, grid, unit) * (sigma / sd0))) > 0:
            raise RuntimeError("fixture path differs from noise.record_noise")
        name = f"case{k}"
        arrays.update({f"{name}_fid_real": re, f"{name}_fid_imag": im, f"{name}_unit_spectrum": unit,
                       f"{name}_noise": final})
        cases.append({"case": name, "seed_sequence_entropy": spec, "role_seed": seed, "record_index": index,
                      "series": series, "offset_ppm": acq["offset_ppm"], "sf_mhz": acq["sf_mhz"],
                      "sigma_target": sigma, "expected_unit_sd": sd0, "realized_sd": float(final.std()),
                      "grid_first_last_ppm": [float(grid[0]), float(grid[-1])],
                      "sha256": {a: sha(arrays[f"{name}_{a}"]) for a in ("fid_real", "fid_imag", "unit_spectrum", "noise")}})
    args.out.mkdir(parents=True, exist_ok=True)
    npz = args.out / "csf_g2_noise_fixture_v1.npz"
    np.savez(npz, axis=axis, window=noise.WINDOW, **arrays)
    desc = {
        "fixture_id": "csf-g2-noise-fixture-v1", "recipe_tag": RECIPE_TAG, "algorithm": __doc__,
        "constants": {"td_complex": noise.TD_COMPLEX, "si": noise.SI, "zf_factor": noise.SI // noise.TD_COMPLEX,
                      "lb_hz": noise.LB_HZ, "sw_hz": noise.SW_HZ, "dwell_s": noise.DWELL_S, "stream_id_noise": 7},
        "axis": cfg["axis"], "axis_sha256": sha(axis), "window_sha256": sha(noise.WINDOW),
        "array_dtype": "float64 little-endian; sha256 over the raw bytes", "cases": cases,
        "npz_file": npz.name, "npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
        "derivatives": "a derivative record carries its parent's noise array unchanged (noise.shared_with_parent)",
        "code": code_provenance(ROOT),
    }
    (args.out / "csf_g2_noise_fixture_v1.json").write_text(json.dumps(desc, indent=1, default=float) + "\n")
    for c in cases:
        print(c["case"], c["seed_sequence_entropy"], c["series"], f"sd {c['realized_sd']:.4f} / {c['sigma_target']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

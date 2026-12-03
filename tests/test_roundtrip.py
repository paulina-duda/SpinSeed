"""Can a consumer rebuild the saved signal from the saved metadata alone?

The rebuild below uses only what the HDF5 carries plus the line-shape
primitives; it never reads SpinBase or the config. A failure means the output is
not self-describing, which is the point of the project goal.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spinforge_simulator import (apply_local_ripple, apply_phase_distortion,  # noqa: E402
                                 generate_signal_from_subpeaks_phase, voigt_profile)


def rebuild_signal(x, s, concentration, positions=None):
    """One signal, from its metadata. `positions` overrides the saved centres for
    the signal-level test, where no reference shift has been applied yet."""
    pos = positions if positions is not None else s["positions"]
    factors = s["multiplet_subpeak_balance_factors"] or [1.0] * len(s["heights"])
    effective = [float(h) * float(f) for h, f in zip(s["heights"], factors)]
    conc = (float(concentration) * float(s.get("manual_signal_scale_factor", 1.0))
            / float(s.get("peak_height_normalization", 1.0)))
    flipped = set(s["multiplet_subpeak_flip_indices"]) if s["multiplet_subpeak_flip_applied"] else set()
    out = np.zeros_like(x)
    for i, (centre, height) in enumerate(zip(pos, effective)):
        line = voigt_profile(x, float(centre), height * conc * float(s["intensity"]),
                             s["gamma"], s["sigma"])
        if i in flipped:
            out = out + apply_phase_distortion(line, x, s["multiplet_subpeak_flip_phase0_deg"],
                                               0.0, float(centre))
        else:
            degrees = s["subpeak_phase0_deg"][i]
            out = out + (np.real(line.astype(np.complex128) * np.exp(1j * np.radians(degrees)))
                         if degrees else line)
    if s["phase_applied"]:
        out = apply_phase_distortion(out, x, s["phase0_deg"], s["phase1_deg"], s["phase_pivot_ppm"])
    if s["multiplet_artifact_applied"]:
        out = apply_phase_distortion(out, x, s["multiplet_phase0_deg"], s["multiplet_phase1_deg"],
                                     s["phase_pivot_ppm"])
        if s["multiplet_ripple_applied"]:
            shifts = s["subpeak_shifts_ppm"] or [0.0] * len(pos)
            centre = float(np.mean(pos)) - float(np.mean(shifts))
            out = apply_local_ripple(out, x, centre, s["multiplet_ripple_amp"],
                                     s["multiplet_ripple_freq"], s["multiplet_ripple_width"],
                                     s["multiplet_ripple_phase_deg"])
    return out


def rebuild_metabolite(x, entry, reference_scale_factor):
    total = np.zeros_like(x)
    for s in entry["signals"]:
        total = total + rebuild_signal(x, s, entry["concentration"])
    first = entry["signals"][0]
    total = apply_phase_distortion(total, x, first["global_phase0_deg"],
                                   first["global_phase1_deg"], first["global_phase_pivot_ppm"])
    return total * float(reference_scale_factor)


AUGMENTATION = {
    "clean": dict(partial_phase_chance=0., signal_phase_chance=0., multiplet_artifact_signal_prob=0.),
    "signal phase": dict(partial_phase_chance=0., signal_phase_chance=1.,
                         signal_phase0_range=(-30, 30), signal_phase1_range=(-40, 40),
                         multiplet_artifact_signal_prob=0.),
    "subpeak phase": dict(partial_phase_chance=1., max_phase_degs=25., signal_phase_chance=0.,
                          multiplet_artifact_signal_prob=0.),
    "everything": dict(partial_phase_chance=.6, max_phase_degs=25., signal_phase_chance=1.,
                       signal_phase0_range=(-30, 30), signal_phase1_range=(-40, 40),
                       multiplet_artifact_signal_prob=1., multiplet_subpeak_balance_sigma=.25,
                       multiplet_subpeak_flip_prob=1., multiplet_flip_prob=.5,
                       multiplet_phase0_range=(-20, 20), multiplet_phase1_range=(-15, 15),
                       multiplet_ripple_prob=1., multiplet_ripple_amp_range=(.02, .05),
                       multiplet_ripple_freq_range=(40, 80), multiplet_ripple_width_range=(.05, .1)),
}


class SignalRoundTripTest(unittest.TestCase):
    def test_metadata_rebuilds_every_augmentation(self):
        x = np.linspace(-1, 11, 4096)
        positions, heights, intensity, concentration = [2.0, 2.01, 2.02, 2.03], [1., .8, .8, 1.], .7, 3.
        for label, options in AUGMENTATION.items():
            for seed in range(4):
                with self.subTest(augmentation=label, seed=seed):
                    profile, meta = generate_signal_from_subpeaks_phase(
                        x=x, signal_dict={"positions": positions, "heights": heights,
                                          "intensity": intensity},
                        concentration=concentration, concentration_mode="peak",
                        rng=np.random.default_rng(100 + seed),
                        gamma_range=(.003, .003), sigma_range=(.003, .003), shift_random=.02,
                        freq_mhz=500., multiplet_artifact_enabled=True, phase_pivot_ppm=4.7,
                        **options)
                    meta = {**meta, "positions": positions, "heights": heights,
                            "intensity": intensity}
                    shifted = [p + meta["shift_ppm"] + s for p, s in
                               zip(positions, meta["subpeak_shifts_ppm"] or [0.] * len(positions))]
                    again = rebuild_signal(x, meta, concentration, positions=shifted)
                    np.testing.assert_allclose(again, profile, rtol=0, atol=1e-9 * np.abs(profile).max())


class StoredProfileRoundTripTest(unittest.TestCase):
    def test_stored_profile_rebuilds_from_hdf5(self):
        with tempfile.TemporaryDirectory(prefix="spinforge roundtrip ") as directory:
            work = Path(directory)
            (work / "spinbase.json").write_text(json.dumps({"metabolites": [
                {"hmdb_id": "TEST0001", "name": "Invented", "anchor": 2.0, "signals": [
                    {"center": 2.0, "positions": [2.0], "heights": [1.], "intensity": .4, "pattern": "s"},
                    {"center": 3.5, "positions": [3.48, 3.5, 3.52], "heights": [1., .9, .7],
                     "intensity": .3, "pattern": "t"}]}],
                "standards": [{"alias": "TSP-d4", "name": "TSP", "signals": [
                    {"center": 0.0, "positions": [0.0], "heights": [1.], "intensity": 1., "pattern": "s"}]}]}))
            (work / "panel.tsv").write_text("hmdb_id\tmin_μM\tmax_μM\nTEST0001\t2\t4\n")
            output = work / "roundtrip.h5"
            config = {
                "spinbase_json_path": "${SPINFORGE_DATA_ROOT}/spinbase.json",
                "artifact_spinbase_json_path": "",
                "metabolites_tsv_path": "${SPINFORGE_DATA_ROOT}/panel.tsv", "num_spectra": 3,
                "output_format": "hdf5", "sqlite_db_path": str(work / "unused.db"),
                "hdf5_output_path": str(output), "ppm_min": -1.0, "ppm_max": 5.0,
                # Wider than the generated range, so the axis shift below cannot
                # crop a different number of edge points per spectrum.
                "save_ppm_min": -2.0, "save_ppm_max": 6.0,
                "n_points": 4096, "freq_mhz": 500, "gamma_range": [.003, .005],
                "sigma_range": [.003, .005], "shift_random": 0.01, "noise_level": 0.0,
                "parallel": False, "seed_rng": 17, "store_metabolite_profiles": True,
                # Both are exercised: reference scaling shifts the axis, normalization
                # divides the saved concentration.
                "normalize_peak_heights": True,
                "standard_alias": "TSP-d4", "standard_concentration": 1000.,
                "reference_alias": "TSP-d4", "reference_scale_mode": "height",
                "reference_target_ppm": 0., "reference_target_amp": 1000., "reference_window": 0.2,
                "use_baseline_library": False, "use_water_library": False,
                "signal_phase_chance": 1., "signal_phase0_range": [-25, 25],
                "signal_phase1_range": [-30, 30], "partial_phase_chance": .5, "max_phase_degs": 20.,
                "global_phase0_range": [-15, 15], "global_phase1_range": [-20, 20],
                "phase_distortion_enabled": True, "phase_distortion_spectrum_prob": 1.,
                "multiplet_artifact_enabled": True, "multiplet_artifact_spectrum_prob": 1.,
                "multiplet_artifact_signal_prob": 1., "multiplet_subpeak_balance_sigma": .25,
                "multiplet_subpeak_flip_prob": .5, "multiplet_flip_prob": .5,
                "multiplet_phase0_range": [-20, 20], "multiplet_phase1_range": [-15, 15],
                "multiplet_ripple_prob": 1., "multiplet_ripple_amp_range": [.02, .05],
                "multiplet_ripple_freq_range": [40, 80], "multiplet_ripple_width_range": [.05, .1],
            }
            (work / "config.yaml").write_text(yaml.safe_dump(config))
            result = subprocess.run(
                [sys.executable, str(ROOT / "src" / "spinforge_simulator.py"),
                 "--config", str(work / "config.yaml")],
                cwd=ROOT, text=True, capture_output=True, timeout=300,
                env={**os.environ, "SPINFORGE_DATA_ROOT": str(work)})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with h5py.File(output, "r") as handle:
                keys = sorted(k for k in handle if k.startswith("spectrum_"))
                self.assertEqual(len(keys), 3)
                # Reference scaling shifts each axis; the saved arrays must still
                # all have the full point count.
                self.assertEqual({handle[k]["ppm"].shape[0] for k in keys}, {4096})
                self.assertGreater(
                    max(abs(json.loads(handle[k].attrs["metadata"])["reference_shift"])
                        for k in keys), 0.0, "fixture no longer exercises the axis shift")
                for key in keys:
                    group = handle[key]
                    metadata = json.loads(group.attrs["metadata"])
                    ppm = group["ppm"][:]
                    for entry in metadata["metabolites_used"]:
                        with self.subTest(spectrum=key, hmdb=entry["hmdb_id"]):
                            stored = group["metabolite_profiles"][entry["hmdb_id"]][:]
                            again = rebuild_metabolite(ppm, entry, metadata["reference_scale_factor"])
                            np.testing.assert_allclose(
                                again, stored, rtol=0, atol=1e-9 * np.abs(stored).max())


if __name__ == "__main__":
    unittest.main()

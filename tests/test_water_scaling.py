"""Water background that follows the simulated signal, on invented spectra and an invented library."""
import hashlib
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
from processing.signal_level import LEVEL_SIGNALS, signal_heights, signal_level  # noqa: E402
from processing.water_scaling import rebuild_water, signal_scaled_water, water_stream  # noqa: E402

TRANSITIONS = [[4.2, 4.5], [5.2, 5.5]]
HEIGHTS = {"lactate": 2e5, "alanine": 5e3, "acetate": 3e4, "glutamine": 1.3e4, "citrate": 1.4e4,
           "creatinine": 2e4}


def invented_signal(x, scale=1.0, missing=()):
    y = np.zeros_like(x)
    for name, (low, high) in LEVEL_SIGNALS.items():
        if name not in missing:
            y += scale * HEIGHTS[name] / (1.0 + ((x - (low + high) / 2) / 0.0008) ** 2)
    return y


def invented_entry(x, carpet=8000.0, key="water_0000"):
    """A flat offset, a carpet hump at 3.75 ppm and a water line at 4.78 ppm."""
    water = (2000.0 + carpet * np.exp(-0.5 * ((x - 3.75) / 0.15) ** 2)
             + 1.5e6 * np.exp(-0.5 * ((x - 4.78) / 0.04) ** 2))
    anchor = float(np.median(water[(x >= 3.70) & (x <= 3.80)]))
    return {"id": key, "ppm": x, "water": water, "metadata": {"source": f"invented {key}", "anchor": anchor}}


class SignalLevelTest(unittest.TestCase):
    def test_level_is_linear_and_ignores_one_absent_metabolite(self):
        x = np.linspace(-0.5, 5.0, 40000)
        reference = signal_heights(x, invented_signal(x))
        self.assertAlmostEqual(signal_level(reference, reference), 1.0, places=12)
        self.assertAlmostEqual(signal_level(signal_heights(x, invented_signal(x, 2.0)), reference), 2.0, places=12)
        # The absent line's tail no longer touches its neighbours' windows, hence not exact.
        absent = signal_heights(x, invented_signal(x, missing=("alanine",)))
        self.assertAlmostEqual(signal_level(absent, reference), 1.0, places=6)


class SignalScaledWaterTest(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-1.0, 11.0, 30000)
        self.entry = invented_entry(np.linspace(-0.6, 10.2, 30000))
        self.signal = invented_signal(self.x)
        self.amplitude = {"reference_heights": signal_heights(self.x, self.signal),
                          "ratio_range": [4000.0, 16000.0], "gain_transitions_ppm": TRANSITIONS}

    def draw(self, signal, seed, **augment):
        return signal_scaled_water(self.x, self.entry, self.amplitude, signal, np.random.default_rng(seed), **augment)

    def test_follows_the_signal_outside_the_water_region_only(self):
        augment = dict(warp_strength=0.05, warp_knots=8, tilt_range=0.05)
        one, _ = self.draw(self.signal, 3, **augment)
        two, _ = self.draw(2.0 * self.signal, 3, **augment)
        outside = (self.x < 4.2) | (self.x > 5.5)
        inside = (self.x >= 4.5) & (self.x <= 5.2)
        np.testing.assert_allclose(two[outside], 2.0 * one[outside], rtol=1e-12)
        np.testing.assert_allclose(two[inside], one[inside], rtol=1e-12)

    def test_anchor_is_level_times_ratio(self):
        curve, meta = self.draw(self.signal, 4)
        anchor = float(np.median(curve[(self.x >= 3.70) & (self.x <= 3.80)]))
        self.assertAlmostEqual(anchor / (meta["signal_level"] * meta["ratio_drawn"]), 1.0, places=3)
        self.assertTrue(4000.0 <= meta["ratio_drawn"] <= 16000.0)

    def test_metadata_rebuilds_the_curve(self):
        curve, meta = self.draw(self.signal, 5, warp_strength=0.05, warp_knots=8, tilt_range=0.05)
        stored = json.loads(json.dumps(meta))   # what the record keeps
        np.testing.assert_allclose(rebuild_water(self.x, self.entry, stored), curve,
                                   rtol=0, atol=1e-9 * np.abs(curve).max())

    def test_stream_is_reproducible_and_leaves_other_draws_alone(self):
        np.random.seed(11)
        before = np.random.get_state()[1].copy()
        first, again, other = (water_stream(42, 7).random(3), water_stream(42, 7).random(3),
                               water_stream(42, 8).random(3))
        np.testing.assert_array_equal(first, again)
        self.assertFalse(np.array_equal(first, other))
        np.testing.assert_array_equal(np.random.get_state()[1], before)


class SignalLevelGenerationTest(unittest.TestCase):
    def test_cli_adds_a_rebuildable_background_and_leaves_the_signal(self):
        with tempfile.TemporaryDirectory(prefix="spinforge water ") as directory:
            work = Path(directory)
            metabolites = []
            for k, (name, (low, high)) in enumerate(LEVEL_SIGNALS.items()):
                centre = round((low + high) / 2, 4)
                metabolites.append({"hmdb_id": f"TEST{k:04d}", "name": f"Invented {name}", "anchor": centre,
                                    "signals": [{"center": centre, "positions": [centre], "heights": [1.0],
                                                 "intensity": 1.0, "nH": 1, "pattern": "s"}]})
            (work / "spinbase.json").write_text(json.dumps({"metabolites": metabolites, "standards": []}))
            (work / "panel.tsv").write_text("hmdb_id\tmin_μM\tmax_μM\n"
                                            + "".join(f"TEST{k:04d}\t1\t3\n" for k in range(len(metabolites))))
            axis = np.linspace(-0.6, 10.2, 30000)
            entries = [invented_entry(axis, 8000.0, "water_0000"), invented_entry(axis, 3000.0, "water_0001")]
            library = work / "shapes.h5"
            with h5py.File(library, "w") as handle:
                handle.attrs["library_metadata"] = json.dumps({"kind": "water_shapes", "version": 1, "amplitude": {
                    "reference_heights": {name: 1.0 for name in LEVEL_SIGNALS}, "ratio_range": [0.02, 0.08],
                    "gain_transitions_ppm": TRANSITIONS}})
                for entry in entries:
                    group = handle.create_group(entry["id"])
                    group.create_dataset("ppm", data=entry["ppm"])
                    group.create_dataset("water", data=entry["water"])
                    group.attrs["metadata"] = json.dumps(entry["metadata"])
            config = {
                "spinbase_json_path": "${SPINFORGE_DATA_ROOT}/spinbase.json", "artifact_spinbase_json_path": "",
                "metabolites_tsv_path": "${SPINFORGE_DATA_ROOT}/panel.tsv", "num_spectra": 4,
                "output_format": "hdf5", "sqlite_db_path": str(work / "unused.db"),
                "ppm_min": -1.0, "ppm_max": 11.0, "n_points": 8192, "freq_mhz": 500,
                "gamma_range": [0.001, 0.001], "sigma_range": [0.001, 0.001], "shift_random": False,
                "noise_level": 0.0, "parallel": False, "seed_rng": 17, "standard_alias": "",
                "reference_scale_mode": "none", "use_baseline_library": False,
                "use_water_library": True, "water_library_path": "${SPINFORGE_DATA_ROOT}/shapes.h5",
                "water_amplitude_mode": "signal_level", "water_gain": 1.0,
                "water_warp_strength": 0.05, "water_warp_knots": 6, "water_tilt_range": 0.05,
            }

            def run(name, **changes):
                output = work / f"{name}.h5"
                path = work / f"{name}.yaml"
                path.write_text(yaml.safe_dump({**config, **changes, "hdf5_output_path": str(output)}))
                result = subprocess.run([sys.executable, str(ROOT / "src" / "spinforge_simulator.py"),
                                         "--config", str(path)], cwd=ROOT, text=True, capture_output=True,
                                        timeout=120, env={**os.environ, "SPINFORGE_DATA_ROOT": str(work)})
                return output, result

            scaled, result = run("scaled")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            plain, result = run("plain", use_water_library=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with h5py.File(scaled, "r") as handle, h5py.File(plain, "r") as reference:
                manifest = json.loads(handle.attrs["dataset_metadata"])
                self.assertEqual(manifest["water_amplitude_mode"], "signal_level")
                self.assertEqual(manifest["water_library_metadata"]["kind"], "water_shapes")
                self.assertEqual(manifest["provenance"]["inputs"]["water_library_path"]["sha256"],
                                 hashlib.sha256(library.read_bytes()).hexdigest())
                levels = []
                for key in sorted(k for k in handle if k.startswith("spectrum_")):
                    group = handle[key]
                    ppm, intensity, water = group["ppm"][:], group["intensity"][:], group["water"][:]
                    meta = json.loads(group.attrs["metadata"])["water"]
                    with self.subTest(spectrum=key):
                        self.assertEqual(meta["water_amplitude_mode"], "signal_level")
                        self.assertTrue(0.02 <= meta["ratio_drawn"] <= 0.08)
                        entry = entries[int(meta["water_id"][-4:])]
                        np.testing.assert_allclose(rebuild_water(ppm, entry, meta), water,
                                                   rtol=0, atol=1e-9 * np.abs(water).max())
                        # The background changes nothing else: the signal is the run without it.
                        signal = reference[key]["intensity"][:]
                        np.testing.assert_allclose(intensity - water, signal, rtol=0,
                                                   atol=1e-9 * np.abs(intensity).max())
                        self.assertAlmostEqual(signal_level(signal_heights(ppm, signal), {n: 1.0 for n in LEVEL_SIGNALS})
                                               / meta["signal_level"], 1.0, places=9)
                    levels.append(meta["signal_level"])
                self.assertGreater(len(set(np.round(levels, 9))), 1, "fixture no longer varies the signal level")
            rejected, result = run("rejected", water_gain=1.1)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("water_gain must be 1.0", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

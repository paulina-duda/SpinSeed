"""Small CLI checks with invented parameters; no experimental or HMDB data."""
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
from spinforge_h5 import spectrum_group_name  # noqa: E402


class GenerationSmokeTest(unittest.TestCase):
    def test_both_routes(self):
        with tempfile.TemporaryDirectory(prefix="spinforge smoke ") as directory:
            work = Path(directory)
            spinbase = work / "spinbase.json"
            spinbase.write_text(json.dumps({"metabolites": [{
                "hmdb_id": "TEST0001", "name": "Invented singlet", "anchor": 2.0,
                "signals": [{"center": 2.0, "positions": [2.0], "heights": [1.0],
                             "intensity": 1.0, "nH": 1, "pattern": "s"}],
            }], "standards": []}))
            panel = work / "panel.tsv"
            panel.write_text("hmdb_id\tmin_μM\tmax_μM\nTEST0001\t1\t1\n")
            config = {
                "spinbase_json_path": "${SPINFORGE_DATA_ROOT}/spinbase.json", "artifact_spinbase_json_path": "",
                "metabolites_tsv_path": "${SPINFORGE_DATA_ROOT}/panel.tsv", "num_spectra": 1,
                "output_format": "hdf5", "sqlite_db_path": str(work / "unused.db"),
                "ppm_min": -1.0, "ppm_max": 5.0, "n_points": 2048,
                "freq_mhz": 500, "gamma_range": [0.01, 0.01],
                "sigma_range": [0.01, 0.01], "shift_random": False,
                "noise_level": 0.0, "parallel": False, "seed_rng": 17,
                "standard_alias": "", "reference_scale_mode": "none",
                "fid_reference_scale_mode": "none", "use_baseline_library": False,
                "use_water_library": False, "store_metabolite_profiles": True,
            }
            for route in ("spinforge_simulator", "spinforge_fid_simulator"):
                previous = None
                for repeat in range(2):
                    with self.subTest(route=route, repeat=repeat):
                        output = work / f"{route}-{repeat}.h5"
                        config["hdf5_output_path"] = str(output)
                        config_path = work / "config.yaml"
                        config_path.write_text(yaml.safe_dump(config))
                        command = [sys.executable, str(ROOT / "src" / f"{route}.py"),
                                   "--config", str(config_path)]
                        if route.endswith("fid_simulator"):
                            command += ["--output", str(output)]
                        result = subprocess.run(command, cwd=ROOT, text=True,
                                                capture_output=True, timeout=60,
                                                env={**os.environ, "SPINFORGE_DATA_ROOT": str(work)})
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        with h5py.File(output, "r") as handle:
                            first = spectrum_group_name(0)
                            self.assertEqual(list(handle), [first])
                            group = handle[first]
                            ppm, intensity = group["ppm"][:], group["intensity"][:]
                            self.assertEqual(ppm.shape, (2048,))
                            self.assertEqual(intensity.shape, ppm.shape)
                            self.assertTrue(np.isfinite(intensity).all())
                            self.assertTrue((np.diff(ppm) > 0).all() or (np.diff(ppm) < 0).all())
                            self.assertAlmostEqual(float(ppm[np.argmax(intensity)]), 2.0, delta=0.02)
                            metadata = json.loads(group.attrs["metadata"])
                            self.assertEqual(metadata["metabolites_used"][0]["hmdb_id"], "TEST0001")
                            if route.endswith("fid_simulator"):
                                fid = group["fid_real"][:] + 1j * group["fid_imag"][:]
                                expected = np.fft.fftshift(np.fft.fft(fid)).real / len(fid)
                                np.testing.assert_allclose(intensity, expected)
                            if previous is not None:
                                np.testing.assert_array_equal(intensity, previous)
                            previous = intensity
                        if route == "spinforge_simulator":
                            with h5py.File(output, "r") as handle:
                                self.assertTrue(handle.attrs["complete"])
                                manifest = json.loads(handle.attrs["dataset_metadata"])
                                self.assertEqual(manifest["actual_count"], 1)
                                self.assertEqual(manifest["seed_rng"], 17)
                                provenance = manifest["provenance"]
                                # Inputs are identified by content, not by path.
                                for key, source in (("spinbase_json_path", spinbase),
                                                    ("metabolites_tsv_path", panel),
                                                    ("config_file", config_path)):
                                    digest = hashlib.sha256(source.read_bytes()).hexdigest()
                                    self.assertEqual(provenance["inputs"][key]["sha256"], digest)
                                self.assertTrue(provenance["code"]["commit"])
                                self.assertIn("dirty", provenance["code"])
                                self.assertTrue(provenance["environment"]["numpy"])
                            # Reusing a path must fail without altering its contents.
                            before = output.read_bytes()
                            rejected = subprocess.run(command, cwd=ROOT, text=True,
                                capture_output=True, timeout=60,
                                env={**os.environ, "SPINFORGE_DATA_ROOT": str(work)})
                            self.assertNotEqual(rejected.returncode, 0)
                            self.assertEqual(before, output.read_bytes())
                            # Explicit overwrite publishes only the new record count.
                            with h5py.File(output, "a") as handle:
                                handle.create_group(spectrum_group_name(1))
                            replaced = subprocess.run(command + ["--overwrite"], cwd=ROOT,
                                text=True, capture_output=True, timeout=60,
                                env={**os.environ, "SPINFORGE_DATA_ROOT": str(work)})
                            self.assertEqual(replaced.returncode, 0, replaced.stderr)
                            with h5py.File(output, "r") as handle:
                                self.assertEqual(list(handle), [spectrum_group_name(0)])
                            # A failing replacement must preserve the completed file.
                            before = output.read_bytes()
                            bad_base = json.loads(spinbase.read_text())
                            original_base = spinbase.read_text()
                            bad_base["metabolites"][0]["signals"] = []
                            spinbase.write_text(json.dumps(bad_base))
                            failed = subprocess.run(command + ["--overwrite"], cwd=ROOT,
                                text=True, capture_output=True, timeout=60,
                                env={**os.environ, "SPINFORGE_DATA_ROOT": str(work)})
                            spinbase.write_text(original_base)
                            self.assertNotEqual(failed.returncode, 0)
                            self.assertEqual(before, output.read_bytes())


if __name__ == "__main__":
    unittest.main()

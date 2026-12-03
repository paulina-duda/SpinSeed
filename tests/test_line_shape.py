"""Line shape fitted on a TSP-like line and handed to every line of a spectrum; invented data only."""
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
from processing.line_shape import fit_voigt, voigt_complex  # noqa: E402

FREQ = 500.0


class FitVoigtTest(unittest.TestCase):
    def test_recovers_widths_phase_and_satellites(self):
        x = np.linspace(-0.05, 0.05, 6001)
        gamma, sigma, phase, fraction, coupling = 0.0011, 0.0004, np.radians(2.0), 0.025, 6.6 / FREQ
        line = voigt_complex(x, 0.0003, 1.0, gamma, sigma)
        line = line + fraction * (voigt_complex(x, 0.0003 - coupling / 2, 1.0, gamma, sigma)
                                  + voigt_complex(x, 0.0003 + coupling / 2, 1.0, gamma, sigma))
        y = (line * np.exp(1j * phase)).real + 3.0 + 20.0 * x
        y = y + np.random.default_rng(1).normal(0.0, 1e-4 * y.max(), x.size)
        fit = fit_voigt(x, y, 0.0, 0.04, FREQ, satellites=True)
        self.assertAlmostEqual(fit["gamma_ppm"], gamma, delta=0.02 * gamma)
        self.assertAlmostEqual(fit["sigma_ppm"], sigma, delta=0.05 * sigma)
        self.assertAlmostEqual(fit["phase_deg"], 2.0, delta=0.1)
        self.assertAlmostEqual(fit["satellite_fraction"], fraction, delta=0.002)
        self.assertAlmostEqual(fit["satellite_j_hz"], 6.6, delta=0.05)

    def test_tells_a_gaussian_line_from_a_lorentzian_one(self):
        x = np.linspace(1.9, 1.94, 4001)
        for gamma, sigma in ((0.0010, 0.0002), (0.0002, 0.0012)):
            with self.subTest(gamma=gamma, sigma=sigma):
                y = voigt_complex(x, 1.92, 1.0, gamma, sigma).real
                fit = fit_voigt(x, y, 1.92, 0.012, FREQ)
                self.assertAlmostEqual(fit["gamma_ppm"], gamma, delta=0.03 * gamma)
                self.assertAlmostEqual(fit["sigma_ppm"], sigma, delta=0.03 * sigma)


class TspPairsGenerationTest(unittest.TestCase):
    def test_every_line_of_a_spectrum_takes_its_pair_and_nothing_else_moves(self):
        with tempfile.TemporaryDirectory(prefix="spinforge line shape ") as directory:
            work = Path(directory)
            metabolites = [{"hmdb_id": f"TEST{k:04d}", "name": f"Invented {k}", "anchor": centre,
                            "signals": [{"center": centre, "positions": [centre, centre + 0.01], "heights": [1.0, 0.8],
                                         "intensity": 1.0, "nH": 2, "pattern": "d"}]}
                           for k, centre in enumerate((1.33, 1.92, 3.05))]
            standards = [{"alias": "TSP-d4", "name": "TSP", "signals": [
                {"center": 0.0, "positions": [0.0], "heights": [1.0], "intensity": 1.0, "pattern": "s"}]}]
            (work / "spinbase.json").write_text(json.dumps({"metabolites": metabolites, "standards": standards}))
            (work / "panel.tsv").write_text("hmdb_id\tmin_μM\tmax_μM\n" + "".join(f"TEST{k:04d}\t1\t3\n" for k in range(3)))
            pairs = [{"source": f"invented {k}", "gamma_ppm": g, "sigma_ppm": s}
                     for k, (g, s) in enumerate(((0.0010, 0.0003), (0.0013, 0.0001), (0.0008, 0.0006)))]
            (work / "pairs.json").write_text(json.dumps({"kind": "line_shape_pairs", "version": 1, "pairs": pairs}))
            config = {
                "spinbase_json_path": "${SPINFORGE_DATA_ROOT}/spinbase.json", "artifact_spinbase_json_path": "",
                "metabolites_tsv_path": "${SPINFORGE_DATA_ROOT}/panel.tsv", "num_spectra": 6,
                "output_format": "hdf5", "sqlite_db_path": str(work / "unused.db"),
                "ppm_min": -1.0, "ppm_max": 5.0, "n_points": 8192, "freq_mhz": 500,
                "gamma_range": [0.0002, 0.0004], "sigma_range": [0.0012, 0.0015], "shift_random": 0.003,
                "noise_level": 0.0, "parallel": False, "seed_rng": 17, "standard_alias": "TSP-d4",
                "standard_concentration": 1000.0, "reference_scale_mode": "none",
                "use_baseline_library": False, "use_water_library": False,
                "signal_phase_chance": 0.5, "signal_phase0_range": [-5, 5], "signal_phase1_range": [-5, 5],
            }

            def run(name, **changes):
                output = work / f"{name}.h5"
                path = work / f"{name}.yaml"
                path.write_text(yaml.safe_dump({**config, **changes, "hdf5_output_path": str(output)}))
                return output, subprocess.run(
                    [sys.executable, str(ROOT / "src" / "spinforge_simulator.py"), "--config", str(path)],
                    cwd=ROOT, text=True, capture_output=True, timeout=120,
                    env={**os.environ, "SPINFORGE_DATA_ROOT": str(work)})

            paired, result = run("paired", line_shape_mode="tsp_pairs",
                                 line_shape_pairs_path="${SPINFORGE_DATA_ROOT}/pairs.json")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            ranged, result = run("ranged")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            chosen = set()
            with h5py.File(paired, "r") as handle, h5py.File(ranged, "r") as reference:
                self.assertEqual(json.loads(handle.attrs["dataset_metadata"])["line_shape_mode"], "tsp_pairs")
                for key in sorted(k for k in handle if k.startswith("spectrum_")):
                    meta = json.loads(handle[key].attrs["metadata"])
                    other = json.loads(reference[key].attrs["metadata"])
                    self.assertNotIn("line_shape", other)
                    pair = pairs[meta["line_shape"]["pair_index"]]
                    chosen.add(meta["line_shape"]["pair_index"])
                    signals = [s for m in meta["metabolites_used"] for s in m["signals"]] + meta["standard_signals"]
                    unchanged = [s for m in other["metabolites_used"] for s in m["signals"]] + other["standard_signals"]
                    with self.subTest(spectrum=key):
                        self.assertEqual({(s["gamma"], s["sigma"]) for s in signals},
                                         {(pair["gamma_ppm"], pair["sigma_ppm"])})
                        self.assertEqual([s["shift_ppm"] for s in signals], [s["shift_ppm"] for s in unchanged])
                        self.assertEqual([s.get("phase0_deg") for s in signals], [s.get("phase0_deg") for s in unchanged])
            self.assertGreater(len(chosen), 1, "fixture no longer varies the pair between spectra")
            _, result = run("missing", line_shape_mode="tsp_pairs")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("line_shape_pairs_path", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

"""Augmented Voigt replay across actual process counts, using invented lines."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spinforge_simulator import simulate_spectrum


class VoigtReplayTest(unittest.TestCase):
    def test_augmented_serial_and_workers(self):
        signals = [{"positions": [1 + i * .01, 1.003 + i * .01],
                    "heights": [1., .6], "intensity": .5, "nH": 3}
                   for i in range(200)]
        base = {"metabolites": [{"hmdb_id": "TEST", "signals": signals}]}
        previous = None
        for workers in (None, 2, 4, 2):
            np.random.seed(17)
            result = simulate_spectrum(
                base, [{("TEST", 1.): signals}], standard_alias="",
                n_points=512, ppm_min=0, ppm_max=4,
                parallel=workers is not None, max_workers=workers,
                signal_phase_chance=1., signal_phase0_range=(-15, 15),
                signal_phase1_range=(-20, 20), partial_phase_chance=.5,
                multiplet_artifact_signal_prob=1.,
                multiplet_subpeak_balance_sigma=.2,
                noise_level=.001, concentration_mode="integral")
            metadata = json.dumps(result[2], sort_keys=True)
            if previous is not None:
                np.testing.assert_array_equal(result[1], previous[1])
                self.assertEqual(metadata, previous[0])
            previous = metadata, result[1]
        # All 200 task streams and continuous phase draws must be distinct.
        def collect(value, key):
            if isinstance(value, dict):
                return ([value[key]] if key in value else []) + [
                    x for v in value.values() for x in collect(v, key)]
            if isinstance(value, list):
                return [x for v in value for x in collect(v, key)]
            return []
        self.assertEqual(len(set(collect(result[2], "rng_seed"))), 200)
        self.assertEqual(len(set(collect(result[2], "phase0_deg"))), 200)

    def test_one_amplitude_rule_without_nh(self):
        """With nH disabled, integral must reduce exactly to the peak rule,
        which is what the CSF reader reconstructs."""
        signals = [{"positions": [1., 1.004], "heights": [1., .6],
                    "intensity": .2, "nH": 3}]
        base = {"metabolites": [{"hmdb_id": "TEST", "signals": signals}]}
        runs = {}
        for mode, use_nh in (("integral", False), ("peak", False), ("integral", True)):
            np.random.seed(5)
            runs[mode, use_nh] = simulate_spectrum(
                base, [{("TEST", 2.): signals}], standard_alias="",
                n_points=512, ppm_min=0, ppm_max=4, parallel=False,
                # integral silently disables this, so pin it as the preset does.
                normalize_peak_heights=False,
                concentration_mode=mode, use_nh_amplitude=use_nh)[1]
        # Algebraically the same expression; the integral branch only differs
        # by the roundoff of multiplying and dividing by the height sum.
        np.testing.assert_allclose(runs["integral", False], runs["peak", False],
                                   rtol=1e-12, atol=0)
        # Enabling nH rescales the signal by nH / (intensity * sum(heights)):
        # 3 / (0.2 * 1.6) = 9.375 here, and 15 for the same nH on a singlet.
        ratio = runs["integral", True].max() / runs["peak", False].max()
        self.assertAlmostEqual(ratio, 3 / (.2 * 1.6), places=9)

    def test_missing_or_empty_reference_rejected(self):
        for base in ({"metabolites": []},
                     {"metabolites": [{"hmdb_id": "TEST", "signals": []}]},
                     {"metabolites": [{"hmdb_id": "TEST", "signals": [
                         {"positions": [1.], "heights": []}]}]}):
            with self.assertRaisesRegex(ValueError, "TEST"):
                simulate_spectrum(base, [{("TEST", 1.): []}], standard_alias="")

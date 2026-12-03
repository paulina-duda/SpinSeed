"""CSF-G1 core: spin patterns, the FID noise path and exact reconstruction of a record."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from csf_g1 import noise, spin  # noqa: E402

F = 500.23995


class SpinPatterns(unittest.TestCase):
    def test_ab_matches_hamiltonian(self):
        check = spin.check_ab_against_hamiltonian(2.62, 79.4, 16.19, F)
        self.assertLess(check["max_position_diff_hz"], 1e-6)
        self.assertLess(check["max_weight_diff"], 1e-9)

    def test_first_order_lactate_close_to_hamiltonian(self):
        j = 6.927
        h = spin.hamiltonian_lines([1.333] * 3 + [4.1207], {(0, 3): j, (1, 3): j, (2, 3): j}, F, [[0, 1, 2], [3]])
        q = h["group"] == 1
        off, w = spin.first_order_multiplet(3, j, F)
        merged = {}
        for p, i in zip(h["ppm"][q], h["intensity"][q]):
            k = int(np.argmin(np.abs(4.1207 + off - p)))
            merged[k] = merged.get(k, 0.0) + i
        self.assertAlmostEqual(sum(merged.values()), 1.0, places=9)
        for k, i in merged.items():
            self.assertAlmostEqual(i, w[k], delta=0.01)
        self.assertLess(np.max(np.abs(h["ppm"][q][:, None] - (4.1207 + off)[None, :]).min(axis=1)) * F, 0.1)

    def test_group_areas_sum_to_spins(self):
        h = spin.hamiltonian_lines([3.252, 3.252, 3.411, 3.411], {(0, 1): -12.4, (0, 2): 6.56, (0, 3): 6.80,
                                                                  (1, 2): 6.60, (1, 3): 6.79, (2, 3): -12.4},
                                   F, [[0, 1], [2, 3]])
        self.assertAlmostEqual(sum(h["group_area"]), 4.0, places=9)


class NoisePath(unittest.TestCase):
    def test_expected_sd(self):
        axis = np.linspace(-0.6, 10.2, 27001)
        rng = np.random.default_rng(7)
        sds = [noise.record_noise(rng, axis, 10.30251, 500.2399507, 3.0)[0].std() for _ in range(40)]
        self.assertAlmostEqual(float(np.mean(sds)) / 3.0, 1.0, delta=0.01)

    def test_refuses_axis_outside_band(self):
        with self.assertRaises(ValueError):
            noise.record_noise(np.random.default_rng(0), np.linspace(-1.0, 11.0, 1000), 10.30251, 500.2399507, 1.0)


class Reconstruction(unittest.TestCase):
    def test_trial_record_rebuilds_with_t1(self):
        t1_path = Path("/home/paulina/Documents/spinsense-ml/scripts/csf_t1/components.py")
        from spinforge_paths import DATA_ROOT
        lib = DATA_ROOT / "derived/csf_g1_r1/library/csf-g1-library-r1.json"
        if not t1_path.is_file() or not lib.is_file():
            self.skipTest("T1 consumer or G1 inputs not available")
        import csf_g1_generate as cli
        from csf_g1 import generate
        cfg = cli.load_config(ROOT / "src/config_csf_g1_r1.yaml")
        ctx = generate.Context(dict(cfg, profiles=cfg["roles"]["trial"]["profiles"]))
        rec = generate.generate(ctx, "trial", 3, "CSF_B_12", 3, 99)
        spec = importlib.util.spec_from_file_location("t1_components_test", t1_path)
        t1 = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = t1
        spec.loader.exec_module(t1)
        m = json.loads(json.dumps(rec["metadata"], default=float))
        t1.validate_full_axis(rec["ppm"], m, {"resolved_config": {"ppm_min": -0.6, "ppm_max": 10.2, "n_points": 27001}})
        signals, _ = t1.parse_components(m)
        total = t1.reconstruct(rec["ppm"], signals, set(), m["reference_shift"]).observed_total
        resid = rec["intensity"] - rec["water"] - rec["noise"] - total
        self.assertLess(np.abs(resid).max() / np.abs(rec["intensity"]).max(), 1e-9)


class RecipeR2(unittest.TestCase):
    def test_amounts_follow_the_snr_rule_and_rebuild_with_t1(self):
        t1_path = Path("/home/paulina/Documents/spinsense-ml/scripts/csf_t1/components.py")
        from spinforge_paths import DATA_ROOT
        if not t1_path.is_file() or not (DATA_ROOT / "derived/csf_g1_r1/library/csf-g1-library-r1.json").is_file():
            self.skipTest("T1 consumer or G1 inputs not available")
        import csf_g1_generate as cli
        from csf_g1 import generate, render
        cfg = cli.load_config(ROOT / "src/config_csf_g1_r2.yaml")
        ctx = generate.Context(dict(cfg, profiles=None))
        rec = generate.generate(ctx, "trial", 7, "CSF_286_8", 7, 123)
        m = json.loads(json.dumps(rec["metadata"], default=float))
        self.assertEqual(m["amount_rule"], "snr_loguniform_v1")
        self.assertIsNone(m["profile_id"])
        sigma = m["noise"]["sigma_target"]
        for u in m["metabolites_used"]:
            lo, hi = (0.5, 4.2) if u["panel"] else (None, None)
            best = max(render.clean_maximum(np.asarray(s["positions"]),
                                            np.asarray(s["heights"]) * s["manual_signal_scale_factor"] * u["amount_positive"],
                                            s["sigma"], s["gamma"], lo=lo, hi=hi)[0] for s in u["signals"])
            self.assertAlmostEqual(best / sigma / u["snr_positive_target"], 1.0, places=9)
            self.assertGreaterEqual(u["snr_positive_target"], 3.0 * (1 - 1e-12))
        lo, hi = m["water"]["level_clip"]
        self.assertTrue(lo <= m["water"]["signal_level"] <= hi)
        spec = importlib.util.spec_from_file_location("t1_components_test_r2", t1_path)
        t1 = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = t1
        spec.loader.exec_module(t1)
        signals, _ = t1.parse_components(m)
        total = t1.reconstruct(rec["ppm"], signals, set(), m["reference_shift"]).observed_total
        self.assertLess(np.abs(rec["intensity"] - rec["water"] - rec["noise"] - total).max()
                        / np.abs(rec["intensity"]).max(), 1e-9)


if __name__ == "__main__":
    unittest.main()

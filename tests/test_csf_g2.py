"""CSF-G2: position marginals and copula, UNKNOWN decoys, bank planning, records, the noise fixture and H v2."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from csf_g1 import library  # noqa: E402
from csf_g2 import banks, positions, roles, unknown  # noqa: E402

F = 500.23995
T1 = Path("/home/paulina/Documents/spinsense-ml/scripts/csf_t1/components.py")


def g2_inputs_available() -> bool:
    from spinforge_paths import DATA_ROOT
    return T1.is_file() and (DATA_ROOT / "derived/csf_g1_r1/library/csf-g1-library-r1.json").is_file()


class Marginal(unittest.TestCase):
    def test_inverse_edges_and_flat_centre(self):
        m = positions.Marginal(1.0, 0.7, 1.5)
        v = np.linspace(0, 1, 2001)
        self.assertLess(np.max(np.abs(m.cdf(m.ppf(v)) - v)), 1e-12)
        self.assertAlmostEqual(float(m.ppf(0.0)), 0.7, places=12)
        self.assertAlmostEqual(float(m.ppf(1.0)), 1.5, places=12)
        self.assertAlmostEqual(float(m.cdf(1.0)), m.pl, places=12)
        self.assertAlmostEqual(m.pl, 0.3 / 0.8, places=12)
        self.assertAlmostEqual(float(m.pdf(0.7) / m.pdf(1.0)), np.exp(-(1 / 0.85) ** 4), places=12)
        self.assertAlmostEqual(float(m.pdf(1.5) / m.pdf(1.0)), np.exp(-(1 / 0.85) ** 4), places=12)
        grid = np.linspace(0.7, 1.5, 200001)
        self.assertAlmostEqual(float(np.trapezoid(m.pdf(grid), grid)), 1.0, places=6)

    def test_no_point_mass(self):
        m = positions.Marginal(0.0, -3e-3, 3e-3)
        x = m.ppf(np.random.default_rng(1).random(20000))
        self.assertEqual(np.unique(x).size, x.size)
        self.assertGreater(stats.kstest(x, m.cdf).pvalue, 1e-3)


class Copula(unittest.TestCase):
    def test_exact_uniform_quantiles_and_kept_dependence(self):
        rng = np.random.default_rng(3)
        sources = [f"s{i}" for i in range(15)]
        a = rng.normal(size=15)
        values = {"p": dict(zip(sources, a)), "q": dict(zip(sources, a + 0.3 * rng.normal(size=15))),
                  "r": {s: v for s, v in zip(sources[2:], rng.normal(size=13))}}
        cop = positions.Copula(values, sources)
        draws = [cop.draw(rng)[0] for _ in range(4000)]
        for p in values:
            u = np.array([d[p] for d in draws])
            self.assertGreater(stats.kstest(u, "uniform").pvalue, 1e-3, p)
        batch = cop.sample(20000, rng)
        for p in values:
            self.assertGreater(stats.kstest(batch[p], "uniform").pvalue, 1e-3, p)
        measured = stats.spearmanr([values["p"][s] for s in sources], [values["q"][s] for s in sources]).statistic
        model = stats.spearmanr(batch["p"], batch["q"]).statistic
        self.assertLess(abs(model - measured), 0.1)


class Unknown(unittest.TestCase):
    def test_variant_keeps_area_and_scales_spacing(self):
        rng = np.random.default_rng(5)
        pos = np.array([4.0993, 4.1131, 4.1270, 4.1408])
        w = np.array([0.125, 0.375, 0.375, 0.125])
        for _ in range(200):
            p2, w2, info = unknown.multiplet_variant(pos, w, rng, F)
            self.assertAlmostEqual(float(w2.sum()), 1.0, places=12)
            s = info["spacing_scale"]
            self.assertTrue(0.70 <= s <= 0.85 or 1.15 <= s <= 1.30)
            np.testing.assert_allclose(p2 - info["centre_ppm"], s * (pos - info["centre_ppm"]), atol=1e-14)
            if info["line_change"]:
                k = info["line_scale"]
                self.assertTrue(0.25 <= k <= 0.50 or 1.50 <= k <= 2.00)

    def test_singlet_targets_get_doublets(self):
        rng = np.random.default_rng(6)
        p, w, info = unknown.variant_for("HMDB0000042__sig0", [1.92], [1.0], 1.92, rng, F)
        self.assertEqual(p.size, 2)
        self.assertTrue(3.0 <= info["j_hz"] <= 8.0)
        self.assertAlmostEqual(float((p[1] - p[0]) * F), info["j_hz"], places=9)
        self.assertEqual(len(unknown.SINGLET_TARGETS) + len(unknown.MULTIPLET_TARGETS), 17)


class Banks(unittest.TestCase):
    def test_roles_and_cal_split(self):
        roles.validate()
        split = roles.cal_split({f"r{i}": ("A" if i % 2 else "B") for i in range(100)}, per_source=20)
        self.assertEqual(sum(v == "cal_fit" for v in split.values()), 40)

    def test_derivatives_balanced_with_positive_focal(self):
        cfg = {"states": {"probabilities": {"positive": 0.7, "trace": 0.1, "absent": 0.2}, "trace_snr_range": [0.5, 3.0]}}
        n = 300
        sources = roles.plan(("A", "B", "C"), n, 7)
        states = banks.parent_states(cfg, 7, n)
        der = banks.assign_derivatives(sources, states, 7)
        self.assertTrue(all(states[i][d["focal"].split("__sig")[0]]["state"] == "positive" for i, d in enumerate(der)))
        for src in "ABC":
            counts = [sum(1 for i, d in enumerate(der) if sources[i] == src and d["type"] == t) for t in
                      ("remove_metabolite", "unknown_in_place", "competitor")]
            self.assertLessEqual(max(counts) - min(counts), 1)
        self.assertTrue(all(d["focal"] in unknown.MULTIPLET_TARGETS for d in der if d["type"] == "unknown_in_place"))
        picks = banks.select_interventions(sources, states, 7, 3, ["A", "B", "C"])
        self.assertEqual(len(picks), 17 * 3)
        self.assertEqual(len({p for p, _ in picks}), len(picks))


@unittest.skipUnless(g2_inputs_available(), "T1 consumer or G1 inputs not available")
class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import csf_g2_generate as cli
        from csf_g2 import generate
        cls.generate = generate
        cls.cfg = cli.load_config(ROOT / "src/config_csf_g2_r1.yaml")
        cls.ctx = generate.Context(cls.cfg)
        spec = importlib.util.spec_from_file_location("t1_components_g2_test", T1)
        cls.t1 = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.t1
        spec.loader.exec_module(cls.t1)

    def rebuild(self, rec):
        m = json.loads(json.dumps(rec["metadata"], default=float))
        m = dict(m, metabolites_used=m["metabolites_used"] + m["decoys_used"])
        signals, _ = self.t1.parse_components(m)
        total = self.t1.reconstruct(rec["ppm"], signals, set(), m["reference_shift"]).observed_total
        return np.abs(rec["intensity"] - rec["water"] - rec["noise"] - total).max() / np.abs(rec["intensity"]).max()

    def test_parent_and_every_derivative_type_rebuild(self):
        g = self.generate
        P = g.parent_state(self.ctx, "test_unit", 11, "CSF_286_8", 123)
        positive = [k for k in library.TARGET_KEYS if P["comps"][k.split("__sig")[0]]["state"] == "positive"]
        self.assertTrue(positive)
        parent = g.build_record(self.ctx, P, None, 11, None)
        self.assertLess(self.rebuild(parent), 1e-9)
        for slot, typ in enumerate(g.BASE_TYPES + g.INTERVENTION_TYPES):
            key = next((k for k in positive if typ != "unknown_in_place" or k in unknown.MULTIPLET_TARGETS), None)
            if key is None:
                continue
            spec = {"bank": "derivative" if typ in g.BASE_TYPES else "intervention", "type": typ, "focal": key, "slot": slot}
            rec = g.build_record(self.ctx, P, spec, 1000 + slot, None)
            self.assertLess(self.rebuild(rec), 1e-9, typ)
            self.assertTrue(np.array_equal(rec["water"], parent["water"]))
            self.assertTrue(np.array_equal(rec["noise"], parent["noise"]))
        again = g.build_record(self.ctx, g.parent_state(self.ctx, "test_unit", 11, "CSF_286_8", 123), None, 11, None)
        self.assertTrue(np.array_equal(again["intensity"], parent["intensity"]))

    def test_positions_inside_supports_and_followers(self):
        g = self.generate
        P = g.parent_state(self.ctx, "test_unit", 2, "CSF_B_10", 5)
        prm, model = P["params"], self.ctx.model
        for p, m in model.marginals.items():
            self.assertTrue(m.a <= prm[p] <= m.b, p)
        self.assertAlmostEqual(prm["creatine_ch2"] - model.constants["creatine_ch2"],
                               prm["creatine_ch3"] - model.marginals["creatine_ch3"].c, places=12)


class NoiseFixture(unittest.TestCase):
    def test_fixture_reproduces(self):
        from spinforge_paths import DATA_ROOT
        from csf_g1 import noise
        path = DATA_ROOT / "derived/csf_g2/noise_fixture/csf_g2_noise_fixture_v1.json"
        if not path.is_file():
            self.skipTest("noise fixture not built")
        desc = json.loads(path.read_text())
        arrays = np.load(path.with_suffix(".npz"))
        axis = arrays["axis"]
        for case in desc["cases"][:2]:
            rng = np.random.default_rng(np.random.SeedSequence(case["seed_sequence_entropy"]))
            out, _ = noise.record_noise(rng, axis, case["offset_ppm"], case["sf_mhz"], case["sigma_target"])
            self.assertTrue(np.array_equal(out, arrays[f"{case['case']}_noise"]))


def h_v2_available() -> bool:
    from spinforge_paths import DATA_ROOT
    return g2_inputs_available() and (DATA_ROOT / "derived/csf_g2/h/csf-g2-h-v2.json").is_file()


class HV2Support(unittest.TestCase):
    def test_multiplier_support_is_central_and_ratio_cv_exact(self):
        import csf_g2_export_h as ex
        for cv in (0.05, 0.10):
            law = ex.multiplier_law(cv)
            dist = stats.lognorm(s=law["sigma_log"], scale=np.exp(law["mu_log"]))
            lo, hi = law["multiplier_support"]
            self.assertAlmostEqual(dist.mean(), 1.0, places=12)
            self.assertAlmostEqual(dist.cdf(lo) / 5e-5, 1.0, places=9)
            self.assertAlmostEqual(dist.sf(hi) / 5e-5, 1.0, places=9)
            self.assertAlmostEqual(np.sqrt(np.expm1(2 * law["sigma_log"] ** 2)), cv, places=12)
            self.assertEqual(law["ratio_range_implied_by_support"], [lo / hi, hi / lo])


@unittest.skipUnless(h_v2_available(), "H v2 or G1 inputs not available")
class HV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import csf_g2_export_h as ex
        from spinforge_paths import DATA_ROOT
        cls.ex = ex
        cls.cfg = ex.load_config(ROOT / "src/config_csf_g2_r1.yaml")
        cls.ctx, cls.h1 = ex.build_v1(cls.cfg)
        cls.h2 = json.loads((DATA_ROOT / "derived/csf_g2/h/csf-g2-h-v2.json").read_text())

    def test_v1_and_v2_rebuild(self):
        from csf_g2 import hlib
        self.assertEqual(self.h1["content_sha256"], self.h2["binding"]["h_v1"]["content_sha256"])
        bind = self.ex.binding(self.ctx, self.h1, self.cfg, ROOT / "src/config_csf_g2_r1.yaml")
        self.assertEqual(self.ex.build_v2(self.ctx, self.cfg, self.h1, bind)["content_sha256"], self.h2["content_sha256"])
        v1 = {k: v for k, v in self.h1.items() if k != "content_sha256"}
        self.assertEqual(hlib.canonical(self.ex.strip_v2(self.h2)), hlib.canonical(v1))

    def test_widths_by_row_follow_render_width(self):
        from csf_g1 import evidence, render
        for comp in self.h2["components"]:
            for s in comp["signals"]:
                for sid, w in s["width"]["by_row"].items():
                    row = self.ctx.rows[sid]
                    inc, _ = evidence.reference_increment(row, self.ctx.pool["delta_class_median_hz"])
                    ref = render.width(row, s["width"]["delta_key"], self.ctx.pool, inc, self.ctx.f_mhz)
                    self.assertEqual((w["sigma_ppm"], w["gamma_ppm"], w["level"]), (ref["sigma"], ref["gamma"], ref["level"]))

    def test_variable_signals_follow_the_library(self):
        for comp in self.h2["components"]:
            entry = self.ctx.lib["entries"][comp["component_id"]]
            p = comp["proportions"]
            variable = comp["kind"] != "standard" and bool(entry.get("proportion_cv_ratio")) and len(entry["signals"]) > 1
            self.assertEqual(bool(p["variable_signals"]), variable, comp["component_id"])
            self.assertEqual(sorted(p["variable_signals"] + p["constant_signals"]),
                             sorted(int(s["signal_index"]) for s in comp["signals"]))

    def test_parent_follows_v2_rules(self):
        from csf_g2 import generate
        comps = {c["component_id"]: c for c in self.h2["components"]}
        for index, source in ((11, "CSF_286_8"), (2, "CSF_B_10")):
            P = generate.parent_state(self.ctx, "test_unit", index, source, 123)
            rng = generate.stream(123, index, "multipliers")
            for hmdb, comp in P["comps"].items():          # drawn in this (sorted) order
                h = comps[hmdb]
                got = np.array([s["multiplier"] for s in comp["signals"]])
                sl = h["proportions"].get("sigma_log")
                want = np.exp(rng.normal(0.0, sl, size=len(got)) - sl * sl / 2) if sl else np.ones(len(got))
                self.assertTrue(np.array_equal(got, want), hmdb)
                for s, hs in zip(comp["signals"], h["signals"]):
                    w = hs["width"]["by_row"][P["row_source"]]
                    self.assertEqual((s["width"]["sigma"], s["width"]["gamma"]), (w["sigma_ppm"], w["gamma_ppm"]))


if __name__ == "__main__":
    unittest.main()

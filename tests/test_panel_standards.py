"""Range/panel sampling: reference standards are left to the standard path."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spinforge_simulator import generate_random_metabolite_set  # noqa: E402

SPINBASE = {
    "metabolites": [{"hmdb_id": "HMDB0000122", "signals": [{"ppm": 5.2}]}],
    "standards": [{"alias": "TSP-d4", "signals": [{"ppm": 0.0}]}],
}


class PanelStandardsTest(unittest.TestCase):
    def test_standard_in_panel_is_not_sampled_as_metabolite(self):
        ranges = {"HMDB0000122": (1.0, 2.0), "TSP-d4": (1000.0, 1000.0)}
        metadata = generate_random_metabolite_set(ranges, SPINBASE)
        ids = [hmdb_id for entry in metadata for (hmdb_id, _conc) in entry]
        self.assertEqual(ids, ["HMDB0000122"])

    def test_standard_alias_match_ignores_case(self):
        metadata = generate_random_metabolite_set({"tsp-D4": (1.0, 1.0)}, SPINBASE)
        self.assertEqual(metadata, [])

    def test_unknown_panel_id_still_raises(self):
        with self.assertRaisesRegex(ValueError, "Panel ID missing from SpinBase: HMDB9999999"):
            generate_random_metabolite_set({"HMDB9999999": (1.0, 2.0)}, SPINBASE)


if __name__ == "__main__":
    unittest.main()

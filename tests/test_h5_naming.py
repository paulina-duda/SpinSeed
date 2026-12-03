"""Spectrum group naming: width, numeric ordering, and reading older files."""
from pathlib import Path
import sys
import tempfile
import unittest

import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spinforge_h5 import (find_spectrum_group, sorted_spectrum_keys,  # noqa: E402
                          spectrum_group_name, spectrum_index)


class SpectrumNamingTest(unittest.TestCase):
    def test_names_sort_as_numbers_up_to_a_million(self):
        for index in (0, 1, 9999, 10000, 999999):
            self.assertEqual(spectrum_index(spectrum_group_name(index)), index)
        edges = [0, 1, 9998, 9999, 10000, 10001, 999998, 999999]
        names = [spectrum_group_name(i) for i in edges]
        self.assertEqual(sorted(names), names,
                         "text order must match numeric order below 1,000,000")
        # One index past the width, the padding no longer holds the order.
        self.assertLess(spectrum_group_name(1000000), spectrum_group_name(999999))

    def test_reads_files_written_with_narrower_padding(self):
        with tempfile.TemporaryDirectory(prefix="spinforge naming ") as directory:
            path = Path(directory) / "old.h5"
            with h5py.File(path, "w") as handle:
                for legacy in ("spectrum_0000", "spectrum_9999", "spectrum_10000"):
                    handle.create_group(legacy)
                handle.create_group("water")
            with h5py.File(path, "r") as handle:
                # Numeric order, not the text order h5py hands back.
                self.assertEqual(sorted_spectrum_keys(handle),
                                 ["spectrum_0000", "spectrum_9999", "spectrum_10000"])
                self.assertNotIn("water", sorted_spectrum_keys(handle))
                for wanted, expected in ((0, "spectrum_0000"), ("9999", "spectrum_9999"),
                                         (10000, "spectrum_10000"),
                                         ("spectrum_0000", "spectrum_0000")):
                    self.assertEqual(find_spectrum_group(handle, wanted), expected)
                self.assertIsNone(find_spectrum_group(handle, 12345))
                self.assertIsNone(find_spectrum_group(handle, "water"))


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

from compare_bias_check_best_worst import discover_chunks


class DiscoverChunksTest(unittest.TestCase):
    def test_selects_scipy_and_untagged_products(self):
        run_name = "example_Nf7501_Nza20"
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            standard = folder / f"Reference_convolved_merged_{run_name}_chunk000.nc"
            scipy = folder / f"Reference_convolved_scipy_merged_{run_name}_chunk000.nc"
            standard.touch()
            scipy.touch()

            self.assertEqual(discover_chunks(folder, run_name, "scipy"), [scipy])
            self.assertEqual(discover_chunks(folder, run_name, ""), [standard, scipy])
            with self.assertRaises(FileNotFoundError):
                discover_chunks(folder, run_name, "missing")


if __name__ == "__main__":
    unittest.main()

import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trajectory_cleanup.output_paths import available_output_path


class OutputPathTests(unittest.TestCase):
    def test_unused_existing_and_collision(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "results"
            self.assertEqual(available_output_path(base), base)
            base.mkdir()
            with patch("trajectory_cleanup.output_paths.datetime") as clock:
                clock.now.return_value = datetime(2026, 1, 2, 3, 4, 5, 123456)
                expected = Path(temp) / "results_20260102_030405_123456"
                self.assertEqual(available_output_path(base), expected)
                expected.mkdir()
                self.assertEqual(
                    available_output_path(base), Path(str(expected) + "_1"),
                )
                self.assertTrue(base.is_dir())


if __name__ == "__main__":
    unittest.main()

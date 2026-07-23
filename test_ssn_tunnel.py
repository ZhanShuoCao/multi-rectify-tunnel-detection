import tempfile
import unittest
from pathlib import Path

from ssn_tunnel import collect_image_paths, make_run_dir, safe_imwrite


class TunnelUtilityTests(unittest.TestCase):
    def test_collect_image_paths_filters_and_sorts_supported_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["b.png", "a.JPG", "note.txt", "c.jpeg"]:
                (root / name).write_bytes(b"x")

            paths = collect_image_paths(root, extensions=(".png", ".jpg"))

            self.assertEqual([p.name for p in paths], ["a.JPG", "b.png"])

    def test_make_run_dir_creates_unique_incremental_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            first = make_run_dir(base, "run")
            second = make_run_dir(base, "run")

            self.assertEqual(first.name, "run")
            self.assertEqual(second.name, "run_001")
            self.assertTrue(first.is_dir())
            self.assertTrue(second.is_dir())

    def test_safe_imwrite_writes_to_unicode_paths(self):
        try:
            import cv2  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("cv2 is not installed in this Python environment")

        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "中文目录" / "热力图.png"
            image = np.zeros((8, 8, 3), dtype=np.uint8)

            safe_imwrite(output, image)

            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()

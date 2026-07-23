import csv
from pathlib import Path
import unittest

from infer_patchcore_tunnel import (
    collect_images,
    compute_center_crop_box_in_original,
    compute_letterbox_geometry,
    find_false_positive_pairs,
    suppress_false_positive_patch_scores,
    write_scores_csv,
)


class InferPatchcoreTunnelTests(unittest.TestCase):
    def test_collect_images_sorts_supported_image_files(self):
        with self.subTest("supported files only"):
            from tempfile import TemporaryDirectory

            with TemporaryDirectory() as tmp:
                image_dir = Path(tmp) / "images"
                image_dir.mkdir()
                (image_dir / "b.png").write_bytes(b"")
                (image_dir / "a.jpg").write_bytes(b"")
                (image_dir / "notes.txt").write_text("skip", encoding="utf-8")

                self.assertEqual(
                    [path.name for path in collect_images(image_dir)],
                    ["a.jpg", "b.png"],
                )

    def test_collect_images_rejects_missing_directory(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(
                FileNotFoundError, "Input directory does not exist"
            ):
                collect_images(Path(tmp) / "missing")

    def test_write_scores_csv_sorts_by_anomaly_score_descending(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_paths = [tmp_path / "b.png", tmp_path / "a.png"]
            output_csv = tmp_path / "scores.csv"

            write_scores_csv(output_csv, image_paths, [2.0, 4.0], [0.25, 0.75])

            with output_csv.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(
                rows,
                [
                    {
                        "rank": "1",
                        "filename": "a.png",
                        "path": str(image_paths[1]),
                        "score": "4.0000000000",
                        "score_normalized": "0.7500000000",
                    },
                    {
                        "rank": "2",
                        "filename": "b.png",
                        "path": str(image_paths[0]),
                        "score": "2.0000000000",
                        "score_normalized": "0.2500000000",
                    },
                ],
            )

    def test_compute_center_crop_box_maps_model_crop_to_original_image(self):
        box = compute_center_crop_box_in_original(
            original_size=(1592, 896), resize=366, crop_size=320
        )

        self.assertEqual(box, (404, 56, 1188, 840))

    def test_compute_letterbox_geometry_preserves_entire_wide_image(self):
        geometry = compute_letterbox_geometry(original_size=(1592, 896), target_size=320)

        self.assertEqual(
            geometry,
            {
                "resized_size": (320, 180),
                "padding": (0, 70, 0, 70),
                "content_box": (0, 70, 320, 250),
            },
        )

    def test_find_false_positive_pairs_matches_masks_by_stem(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            mask_dir = root / "masks"
            image_dir.mkdir()
            mask_dir.mkdir()
            image = image_dir / "frame_001.png"
            mask = mask_dir / "frame_001.png"
            image.write_bytes(b"image")
            mask.write_bytes(b"mask")
            (mask_dir / "unmatched.png").write_bytes(b"mask")

            self.assertEqual(find_false_positive_pairs(mask_dir, image_dir), [(image, mask)])

    def test_suppress_false_positive_patch_scores_reduces_near_fp_scores(self):
        suppressed = suppress_false_positive_patch_scores(
            patch_scores=[10.0, 10.0, 10.0],
            fp_distances=[0.0, 5.0, 10.0],
            fp_radius=10.0,
            min_factor=0.2,
        )

        for actual, expected in zip(suppressed.tolist(), [2.0, 6.0, 10.0]):
            self.assertAlmostEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()

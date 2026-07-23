import csv
from pathlib import Path
import unittest

from PIL import Image

from annotate_false_positives import (
    AnnotationItem,
    canvas_to_image_point,
    draw_brush_on_mask,
    draw_rectangle_on_mask,
    load_annotation_items,
)


class AnnotateFalsePositivesTests(unittest.TestCase):
    def test_load_annotation_items_uses_scores_order_and_stem_matching(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            overlays = root / "overlays"
            images.mkdir()
            overlays.mkdir()
            for name in ["b.png", "a.png"]:
                Image.new("RGB", (4, 4)).save(images / name)
                Image.new("RGB", (4, 4)).save(overlays / name)
            scores = root / "scores.csv"
            with scores.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["rank", "filename", "path", "score", "score_normalized"])
                writer.writerow([1, "b.png", str(images / "b.png"), 2.0, 1.0])
                writer.writerow([2, "a.png", str(images / "a.png"), 1.0, 0.0])

            items = load_annotation_items(images, overlays, scores)

            self.assertEqual([item.image_path.name for item in items], ["b.png", "a.png"])
            self.assertEqual([item.overlay_path.name for item in items], ["b.png", "a.png"])

    def test_canvas_to_image_point_maps_displayed_image_area(self):
        item = AnnotationItem(
            image_path=Path("a.png"),
            overlay_path=Path("a.png"),
            score_normalized=0.0,
        )

        self.assertEqual(
            canvas_to_image_point(110, 220, display_origin=(10, 20), display_scale=0.5),
            (200, 400),
        )

    def test_draw_rectangle_on_mask_marks_region(self):
        mask = Image.new("L", (10, 10), 0)

        draw_rectangle_on_mask(mask, (2, 3), (5, 7), value=255)

        self.assertEqual(mask.getpixel((2, 3)), 255)
        self.assertEqual(mask.getpixel((5, 7)), 255)
        self.assertEqual(mask.getpixel((1, 3)), 0)

    def test_draw_brush_on_mask_marks_disc(self):
        mask = Image.new("L", (20, 20), 0)

        draw_brush_on_mask(mask, (10, 10), radius=3, value=255)

        self.assertEqual(mask.getpixel((10, 10)), 255)
        self.assertEqual(mask.getpixel((13, 10)), 255)
        self.assertEqual(mask.getpixel((14, 10)), 0)


if __name__ == "__main__":
    unittest.main()

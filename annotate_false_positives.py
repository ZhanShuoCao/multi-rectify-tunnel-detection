import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageDraw, ImageTk


SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


@dataclass
class AnnotationItem:
    image_path: Path
    overlay_path: Path
    score_normalized: float


def collect_images(image_dir):
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    return sorted(
        [
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ],
        key=lambda path: path.name.lower(),
    )


def load_scores(scores_path):
    if scores_path is None:
        return None
    scores_path = Path(scores_path)
    if not scores_path.exists():
        return None
    with scores_path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_annotation_items(images_dir, overlays_dir=None, scores_path=None):
    images = collect_images(images_dir)
    images_by_stem = {path.stem.lower(): path for path in images}
    overlays_by_stem = {}
    if overlays_dir is not None:
        overlays_by_stem = {
            path.stem.lower(): path for path in collect_images(overlays_dir)
        }

    score_rows = load_scores(scores_path)
    items = []
    if score_rows:
        for row in score_rows:
            filename = row.get("filename") or Path(row.get("path", "")).name
            stem = Path(filename).stem.lower()
            image_path = images_by_stem.get(stem)
            if image_path is None:
                continue
            score = float(row.get("score_normalized") or 0.0)
            items.append(
                AnnotationItem(
                    image_path=image_path,
                    overlay_path=overlays_by_stem.get(stem, image_path),
                    score_normalized=score,
                )
            )
        return items

    for image_path in images:
        items.append(
            AnnotationItem(
                image_path=image_path,
                overlay_path=overlays_by_stem.get(image_path.stem.lower(), image_path),
                score_normalized=0.0,
            )
        )
    return items


def canvas_to_image_point(canvas_x, canvas_y, display_origin, display_scale):
    image_x = int(round((canvas_x - display_origin[0]) / display_scale))
    image_y = int(round((canvas_y - display_origin[1]) / display_scale))
    return image_x, image_y


def clamp_point(point, image_size):
    x = min(max(point[0], 0), image_size[0] - 1)
    y = min(max(point[1], 0), image_size[1] - 1)
    return x, y


def draw_rectangle_on_mask(mask, start, end, value=255):
    draw = ImageDraw.Draw(mask)
    x0, y0 = start
    x1, y1 = end
    box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    draw.rectangle(box, fill=value)


def draw_brush_on_mask(mask, center, radius, value=255):
    draw = ImageDraw.Draw(mask)
    x, y = center
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=value)


class FalsePositiveAnnotator:
    def __init__(self, root, items, output_masks, brush_radius=18):
        self.root = root
        self.items = items
        self.output_masks = Path(output_masks)
        self.output_masks.mkdir(parents=True, exist_ok=True)
        self.brush_radius = brush_radius

        self.index = 0
        self.mode = tk.StringVar(value="brush")
        self.show_overlay = tk.BooleanVar(value=True)
        self.display_origin = (0, 0)
        self.display_scale = 1.0
        self.current_image = None
        self.current_overlay = None
        self.current_mask = None
        self.undo_stack = []
        self.drag_start = None
        self.preview_id = None
        self.tk_image = None

        self._build_ui()
        self._bind_events()
        self.load_current()

    def _build_ui(self):
        self.root.title("False Positive Annotator")
        self.root.geometry("1280x820")

        toolbar = tk.Frame(self.root)
        toolbar.pack(side=tk.TOP, fill=tk.X)

        for label, mode in [("Brush", "brush"), ("Eraser", "erase"), ("Rect", "rect")]:
            tk.Radiobutton(toolbar, text=label, variable=self.mode, value=mode).pack(
                side=tk.LEFT, padx=4
            )
        tk.Checkbutton(toolbar, text="Show overlay", variable=self.show_overlay, command=self.refresh_canvas).pack(
            side=tk.LEFT, padx=8
        )
        tk.Button(toolbar, text="Prev (A)", command=self.prev_image).pack(side=tk.LEFT, padx=4)
        tk.Button(toolbar, text="Next (D)", command=self.next_image).pack(side=tk.LEFT, padx=4)
        tk.Button(toolbar, text="Save (S)", command=self.save_mask).pack(side=tk.LEFT, padx=4)
        tk.Button(toolbar, text="Undo (U)", command=self.undo).pack(side=tk.LEFT, padx=4)
        tk.Button(toolbar, text="Clear (C)", command=self.clear_mask).pack(side=tk.LEFT, padx=4)

        self.status = tk.Label(toolbar, anchor="w")
        self.status.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)

        body = tk.Frame(self.root)
        body.pack(fill=tk.BOTH, expand=True)
        self.listbox = tk.Listbox(body, width=42)
        self.listbox.pack(side=tk.LEFT, fill=tk.Y)
        self.listbox.bind("<<ListboxSelect>>", self.on_list_select)
        self.canvas = tk.Canvas(body, bg="#202020", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        for idx, item in enumerate(self.items):
            self.listbox.insert(
                tk.END, f"{idx + 1:03d}  {item.score_normalized:.4f}  {item.image_path.name}"
            )

    def _bind_events(self):
        self.canvas.bind("<Configure>", lambda _event: self.refresh_canvas())
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.root.bind("a", lambda _event: self.prev_image())
        self.root.bind("d", lambda _event: self.next_image())
        self.root.bind("<Left>", lambda _event: self.prev_image())
        self.root.bind("<Right>", lambda _event: self.next_image())
        self.root.bind("s", lambda _event: self.save_mask())
        self.root.bind("u", lambda _event: self.undo())
        self.root.bind("c", lambda _event: self.clear_mask())
        self.root.bind("b", lambda _event: self.mode.set("brush"))
        self.root.bind("e", lambda _event: self.mode.set("erase"))
        self.root.bind("r", lambda _event: self.mode.set("rect"))
        self.root.bind("+", lambda _event: self.change_brush(3))
        self.root.bind("-", lambda _event: self.change_brush(-3))

    def current_item(self):
        return self.items[self.index]

    def mask_path_for_item(self, item):
        return self.output_masks / item.image_path.name

    def load_current(self):
        item = self.current_item()
        self.current_image = Image.open(item.image_path).convert("RGB")
        self.current_overlay = Image.open(item.overlay_path).convert("RGB")
        mask_path = self.mask_path_for_item(item)
        if mask_path.exists():
            self.current_mask = Image.open(mask_path).convert("L")
            if self.current_mask.size != self.current_image.size:
                self.current_mask = self.current_mask.resize(
                    self.current_image.size, resample=Image.NEAREST
                )
        else:
            self.current_mask = Image.new("L", self.current_image.size, 0)
        self.undo_stack.clear()
        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(self.index)
        self.listbox.see(self.index)
        self.refresh_canvas()

    def base_image(self):
        if self.show_overlay.get():
            return self.current_overlay
        return self.current_image

    def composed_image(self):
        base = self.base_image().copy()
        highlight = Image.new("RGB", base.size, (255, 0, 0))
        return Image.composite(Image.blend(base, highlight, 0.45), base, self.current_mask)

    def refresh_canvas(self):
        if self.current_image is None:
            return
        canvas_w = max(self.canvas.winfo_width(), 1)
        canvas_h = max(self.canvas.winfo_height(), 1)
        image_w, image_h = self.current_image.size
        self.display_scale = min(canvas_w / image_w, canvas_h / image_h)
        display_w = max(int(image_w * self.display_scale), 1)
        display_h = max(int(image_h * self.display_scale), 1)
        self.display_origin = ((canvas_w - display_w) // 2, (canvas_h - display_h) // 2)

        display = self.composed_image().resize((display_w, display_h), Image.BILINEAR)
        self.tk_image = ImageTk.PhotoImage(display)
        self.canvas.delete("all")
        self.canvas.create_image(
            self.display_origin[0],
            self.display_origin[1],
            anchor=tk.NW,
            image=self.tk_image,
        )
        item = self.current_item()
        self.status.config(
            text=(
                f"{self.index + 1}/{len(self.items)}  {item.image_path.name}  "
                f"score={item.score_normalized:.4f}  mode={self.mode.get()}  "
                f"brush={self.brush_radius}px"
            )
        )

    def image_point_from_event(self, event):
        point = canvas_to_image_point(
            event.x, event.y, self.display_origin, self.display_scale
        )
        return clamp_point(point, self.current_image.size)

    def push_undo(self):
        self.undo_stack.append(self.current_mask.copy())
        if len(self.undo_stack) > 25:
            self.undo_stack.pop(0)

    def on_mouse_down(self, event):
        self.drag_start = self.image_point_from_event(event)
        self.push_undo()
        if self.mode.get() in {"brush", "erase"}:
            self.paint_at_event(event)

    def on_mouse_drag(self, event):
        if self.mode.get() == "rect":
            self.show_rect_preview(event)
        else:
            self.paint_at_event(event)

    def on_mouse_up(self, event):
        if self.mode.get() == "rect" and self.drag_start is not None:
            end = self.image_point_from_event(event)
            draw_rectangle_on_mask(self.current_mask, self.drag_start, end, value=255)
            self.drag_start = None
            self.preview_id = None
            self.refresh_canvas()

    def paint_at_event(self, event):
        point = self.image_point_from_event(event)
        value = 0 if self.mode.get() == "erase" else 255
        draw_brush_on_mask(self.current_mask, point, self.brush_radius, value=value)
        self.refresh_canvas()

    def show_rect_preview(self, event):
        if self.drag_start is None:
            return
        self.refresh_canvas()
        end = self.image_point_from_event(event)
        x0 = self.display_origin[0] + self.drag_start[0] * self.display_scale
        y0 = self.display_origin[1] + self.drag_start[1] * self.display_scale
        x1 = self.display_origin[0] + end[0] * self.display_scale
        y1 = self.display_origin[1] + end[1] * self.display_scale
        self.preview_id = self.canvas.create_rectangle(
            x0, y0, x1, y1, outline="#ff3333", width=2
        )

    def save_mask(self):
        item = self.current_item()
        self.current_mask.save(self.mask_path_for_item(item))
        self.status.config(text=f"Saved: {self.mask_path_for_item(item)}")

    def clear_mask(self):
        self.push_undo()
        self.current_mask = Image.new("L", self.current_image.size, 0)
        self.refresh_canvas()

    def undo(self):
        if not self.undo_stack:
            return
        self.current_mask = self.undo_stack.pop()
        self.refresh_canvas()

    def change_brush(self, delta):
        self.brush_radius = max(1, self.brush_radius + delta)
        self.refresh_canvas()

    def prev_image(self):
        self.save_mask()
        self.index = (self.index - 1) % len(self.items)
        self.load_current()

    def next_image(self):
        self.save_mask()
        self.index = (self.index + 1) % len(self.items)
        self.load_current()

    def on_list_select(self, _event):
        selection = self.listbox.curselection()
        if not selection:
            return
        selected = selection[0]
        if selected == self.index:
            return
        self.save_mask()
        self.index = selected
        self.load_current()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="GUI for marking false-positive regions as binary masks."
    )
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--overlays", type=Path, default=None)
    parser.add_argument("--scores", type=Path, default=None)
    parser.add_argument("--output_masks", type=Path, required=True)
    parser.add_argument("--brush_radius", type=int, default=18)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    items = load_annotation_items(args.images, args.overlays, args.scores)
    if not items:
        raise RuntimeError("No images found to annotate.")
    root = tk.Tk()
    FalsePositiveAnnotator(root, items, args.output_masks, args.brush_radius)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        messagebox.showinfo("Exit", "Annotation window closed.")


if __name__ == "__main__":
    main()

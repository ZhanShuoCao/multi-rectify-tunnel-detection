import argparse
import csv
import random
import sys
from pathlib import Path


DEFAULT_REPO = Path(r"D:\Desktop\SuperSimpleNet-main")
DEFAULT_TRAIN = Path(r"D:\Desktop\Procon-data\tunnel\train\good")
DEFAULT_TEST = Path(r"D:\Desktop\Procon-data\tunnel\test\nolabel")
DEFAULT_OUTPUT = Path(r"C:\Users\czs\Documents\无监督算法挑选\results\tunnel_ssn")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def collect_image_paths(root: Path, extensions: tuple[str, ...] = IMAGE_EXTENSIONS) -> list[Path]:
    """Return supported image files in deterministic order."""
    root = Path(root)
    allowed = {ext.lower() for ext in extensions}
    return sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.lower() in allowed),
        key=lambda p: p.name.lower(),
    )


def make_run_dir(base: Path, name: str) -> Path:
    """Create a run directory, adding _001, _002, ... when needed."""
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    candidate = base / name
    if not candidate.exists():
        candidate.mkdir()
        return candidate

    index = 1
    while True:
        candidate = base / f"{name}_{index:03d}"
        if not candidate.exists():
            candidate.mkdir()
            return candidate
        index += 1


def safe_imwrite(path: Path, image) -> None:
    """Write an image to paths that may contain non-ASCII characters on Windows."""
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    success, buffer = cv2.imencode(path.suffix, image)
    if not success:
        raise RuntimeError(f"Could not encode image for: {path}")
    buffer.tofile(str(path))


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_rgb_image(path: Path, image_size: tuple[int, int]):
    import cv2
    import numpy as np

    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Could not read image: {path}")

    image_bgr = cv2.resize(image_bgr, (image_size[1], image_size[0]), interpolation=cv2.INTER_AREA)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return image_rgb, image_bgr


class TunnelImageDataset:
    def __init__(self, paths: list[Path], image_size: tuple[int, int]):
        self.paths = paths
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        import numpy as np
        import torch

        path = self.paths[index]
        image_rgb, _ = load_rgb_image(path, self.image_size)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image_rgb - mean) / std
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()
        return {"image": image, "path": str(path)}


def collate_batch(items: list[dict]):
    import torch

    return {
        "image": torch.stack([item["image"] for item in items]),
        "path": [item["path"] for item in items],
    }


def build_config(args: argparse.Namespace) -> dict:
    return {
        "backbone": args.backbone,
        "layers": ["layer2", "layer3"],
        "patch_size": 3,
        "noise": True,
        "perlin": True,
        "no_anomaly": "empty",
        "bad": True,
        "overlap": True,
        "adapt_cls_feat": False,
        "noise_std": args.noise_std,
        "perlin_thr": args.perlin_thr,
        "image_size": (args.image_size, args.image_size),
        "seed": args.seed,
        "batch": args.batch_size,
        "epochs": args.epochs,
        "seg_lr": args.seg_lr,
        "dec_lr": args.dec_lr,
        "adapt_lr": args.adapt_lr,
        "gamma": 0.4,
        "stop_grad": True,
        "clip_grad": False,
    }


def import_supersimplenet(repo: Path):
    repo = Path(repo)
    if not repo.exists():
        raise FileNotFoundError(f"SuperSimpleNet repo not found: {repo}")
    sys.path.insert(0, str(repo))

    from common.loss import focal_loss
    from model.supersimplenet import SuperSimpleNet

    return SuperSimpleNet, focal_loss


def train_one_model(model, focal_loss, train_loader, config: dict, device: str) -> None:
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm

    optimizer, scheduler = model.get_optimizers()
    model.to(device)

    for epoch in range(config["epochs"]):
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}/{config['epochs']}", unit="batch")
        for step, batch in enumerate(progress, start=1):
            optimizer.zero_grad(set_to_none=True)

            images = batch["image"].to(device)
            labels = torch.zeros(images.shape[0], device=device, dtype=torch.float32)
            mask = torch.zeros(
                images.shape[0],
                1,
                config["image_size"][0],
                config["image_size"][1],
                device=device,
                dtype=torch.float32,
            )
            mask = F.interpolate(mask, size=(model.fh, model.fw), mode="bilinear", align_corners=True)

            anomaly_map, score, mask, labels = model.forward(images, mask, labels)
            seg_focal = focal_loss(torch.sigmoid(anomaly_map), mask, reduction=None)

            seg_l1 = torch.zeros_like(anomaly_map)
            normal_scores = anomaly_map[mask == 0]
            anomalous_scores = anomaly_map[mask > 0]
            seg_l1[mask == 0] = torch.clip(normal_scores + 0.5, min=0)
            seg_l1[mask > 0] = torch.clip(-anomalous_scores + 0.5, min=0)

            good_loss = seg_l1[mask == 0]
            bad_loss = seg_l1[mask > 0]
            good_loss = good_loss.mean() if len(good_loss) else 0
            bad_loss = bad_loss.mean() if len(bad_loss) else 0
            seg_loss = good_loss + bad_loss + seg_focal.mean()
            loss = seg_loss + focal_loss(torch.sigmoid(score), labels)

            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            progress.set_postfix(loss=round(total_loss / step, 5))

        scheduler.step()


def normalize_maps(anomaly_maps):
    import torch

    maps = torch.cat(anomaly_maps)
    min_val = maps.flatten().min()
    max_val = maps.flatten().max()
    denom = max_val - min_val
    if float(denom) == 0.0:
        return torch.zeros_like(maps)
    return (maps - min_val) / denom


def save_heatmap(image_path: Path, anomaly_map, score: float, seg_score: float, output_dir: Path, image_size: tuple[int, int]) -> None:
    import cv2
    import numpy as np

    _, image_bgr = load_rgb_image(image_path, image_size)
    heat = (anomaly_map.squeeze().numpy() * 255).clip(0, 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image_bgr, 0.55, heat_color, 0.45, 0)

    label = f"score={score:.4f} seg={seg_score:.4f}"
    cv2.putText(overlay, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(overlay, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

    panel = cv2.hconcat([image_bgr, heat_color, overlay])
    (output_dir / "heatmaps").mkdir(parents=True, exist_ok=True)
    (output_dir / "anomaly_maps").mkdir(parents=True, exist_ok=True)
    safe_imwrite(output_dir / "heatmaps" / f"{image_path.stem}.png", panel)
    safe_imwrite(output_dir / "anomaly_maps" / f"{image_path.stem}.png", heat)


def infer_and_save(model, test_loader, output_dir: Path, image_size: tuple[int, int], device: str) -> None:
    import torch
    from tqdm import tqdm

    model.to(device)
    model.eval()

    all_maps = []
    all_scores = []
    all_seg_scores = []
    all_paths = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="infer", unit="batch"):
            images = batch["image"].to(device)
            anomaly_map, score = model.forward(images)
            anomaly_map = anomaly_map.detach().cpu()
            score = torch.sigmoid(score.detach().cpu())
            seg_score = anomaly_map.reshape(anomaly_map.shape[0], -1).max(dim=1).values

            all_maps.append(anomaly_map)
            all_scores.extend(float(x) for x in score)
            all_seg_scores.extend(float(x) for x in seg_score)
            all_paths.extend(Path(p) for p in batch["path"])

    normalized_maps = normalize_maps(all_maps)
    normalized_seg_scores = normalized_maps.reshape(normalized_maps.shape[0], -1).max(dim=1).values

    rows = []
    for index, image_path in enumerate(all_paths):
        score = all_scores[index]
        seg_score = float(normalized_seg_scores[index])
        save_heatmap(image_path, normalized_maps[index], score, seg_score, output_dir, image_size)
        rows.append(
            {
                "image": str(image_path),
                "score": f"{score:.8f}",
                "seg_score": f"{seg_score:.8f}",
                "heatmap": str(output_dir / "heatmaps" / f"{image_path.stem}.png"),
                "anomaly_map": str(output_dir / "anomaly_maps" / f"{image_path.stem}.png"),
            }
        )

    rows.sort(key=lambda row: float(row["seg_score"]), reverse=True)
    with open(output_dir / "scores.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "score", "seg_score", "heatmap", "anomaly_map"])
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SuperSimpleNet on tunnel good images and export heatmaps for unlabeled test images.")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", default="wide_resnet50_2")
    parser.add_argument("--perlin-thr", type=float, default=0.2)
    parser.add_argument("--noise-std", type=float, default=0.015)
    parser.add_argument("--seg-lr", type=float, default=0.0002)
    parser.add_argument("--dec-lr", type=float, default=0.0002)
    parser.add_argument("--adapt-lr", type=float, default=0.0001)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    args = parse_args()
    seed_everything(args.seed)

    train_paths = collect_image_paths(args.train_dir, extensions=(".png",))
    test_paths = collect_image_paths(args.test_dir, extensions=(".png",))
    if not train_paths:
        raise RuntimeError(f"No training PNG images found in {args.train_dir}")
    if not test_paths:
        raise RuntimeError(f"No test PNG images found in {args.test_dir}")

    output_dir = make_run_dir(args.output_dir, args.run_name)
    image_size = (args.image_size, args.image_size)
    config = build_config(args)
    SuperSimpleNet, focal_loss = import_supersimplenet(args.repo)

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    print(f"device: {device}")
    print(f"train images: {len(train_paths)}")
    print(f"test images: {len(test_paths)}")
    print(f"output: {output_dir}")

    model = SuperSimpleNet(image_size=image_size, config=config)
    if args.checkpoint:
        model.load_model(args.checkpoint)
    else:
        train_dataset = TunnelImageDataset(train_paths, image_size=image_size)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_batch,
        )
        train_one_model(model, focal_loss, train_loader, config, device)
        checkpoint_dir = output_dir / "checkpoint"
        model.save_model(checkpoint_dir)

    test_dataset = TunnelImageDataset(test_paths, image_size=image_size)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
    )
    infer_and_save(model, test_loader, output_dir, image_size, device)
    print(f"scores: {output_dir / 'scores.csv'}")
    print(f"heatmaps: {output_dir / 'heatmaps'}")


if __name__ == "__main__":
    main()

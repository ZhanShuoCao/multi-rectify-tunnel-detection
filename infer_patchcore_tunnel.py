import argparse
import csv
import logging
import sys
from datetime import datetime
from pathlib import Path


LOGGER = logging.getLogger("infer_patchcore_tunnel")

DEFAULT_PATCHCORE_ROOT = Path(r"D:\Desktop\patchcore-inspection-main")
DEFAULT_TRAIN_GOOD = Path(r"D:\Desktop\Procon-data\tunnel\train\good")
DEFAULT_TEST_IMAGES = Path(r"D:\Desktop\Procon-data\tunnel\test\nolabel")
DEFAULT_OUTPUT_ROOT = Path.cwd() / "outputs" / "patchcore_tunnel"
SUPPORTED_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def collect_images(image_dir):
    image_dir = Path(image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {image_dir}")
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {image_dir}")

    image_paths = [
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return sorted(image_paths, key=lambda path: path.name.lower())


def find_false_positive_pairs(mask_dir, image_dir):
    masks = collect_images(mask_dir)
    images = collect_images(image_dir)
    images_by_stem = {path.stem.lower(): path for path in images}
    pairs = []
    for mask_path in masks:
        image_path = images_by_stem.get(mask_path.stem.lower())
        if image_path is None:
            LOGGER.warning("No matching image found for false-positive mask: %s", mask_path)
            continue
        pairs.append((image_path, mask_path))
    return pairs


def write_scores_csv(output_csv, image_paths, scores, normalized_scores):
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = sorted(
        zip(image_paths, scores, normalized_scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "filename", "path", "score", "score_normalized"])
        for rank, (image_path, score, normalized_score) in enumerate(rows, start=1):
            writer.writerow(
                [
                    rank,
                    Path(image_path).name,
                    str(image_path),
                    f"{float(score):.10f}",
                    f"{float(normalized_score):.10f}",
                ]
            )


class FolderImageDataset:
    def __init__(self, image_paths, transform_img, imagesize):
        self.image_paths = list(image_paths)
        self.transform_img = transform_img
        self.imagesize = (3, imagesize, imagesize)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        import torch
        from PIL import Image

        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        image = self.transform_img(image)
        return {
            "image": image,
            "mask": torch.zeros([1, *image.size()[1:]]),
            "is_anomaly": 0,
            "image_path": str(image_path),
            "image_name": image_path.name,
        }


def normalize(values):
    import numpy as np

    values = np.asarray(values, dtype=float)
    value_min = float(values.min())
    value_max = float(values.max())
    if value_max == value_min:
        return np.zeros_like(values, dtype=float)
    return (values - value_min) / (value_max - value_min)


def suppress_false_positive_patch_scores(
    patch_scores, fp_distances, fp_radius, min_factor
):
    import numpy as np

    patch_scores = np.asarray(patch_scores, dtype=float)
    fp_distances = np.asarray(fp_distances, dtype=float)
    if fp_radius <= 0:
        return patch_scores
    factors = min_factor + (1.0 - min_factor) * np.clip(
        fp_distances / fp_radius, 0.0, 1.0
    )
    return patch_scores * factors


def choose_fp_radius(fp_distances, percentile):
    import numpy as np

    fp_distances = np.asarray(fp_distances, dtype=float)
    if len(fp_distances) == 0:
        return 0.0
    radius = float(np.percentile(fp_distances, percentile))
    if radius <= 0:
        positive_distances = fp_distances[fp_distances > 0]
        if len(positive_distances):
            radius = float(np.percentile(positive_distances, percentile))
    return radius


def compute_resized_size(original_size, resize):
    width, height = original_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {original_size}")
    if width < height:
        resized_width = resize
        resized_height = int(resize * height / width)
    else:
        resized_height = resize
        resized_width = int(resize * width / height)
    return resized_width, resized_height


def compute_center_crop_box_in_original(original_size, resize, crop_size):
    original_width, original_height = original_size
    resized_width, resized_height = compute_resized_size(original_size, resize)
    crop_left = int(round((resized_width - crop_size) / 2.0))
    crop_top = int(round((resized_height - crop_size) / 2.0))
    crop_right = crop_left + crop_size
    crop_bottom = crop_top + crop_size

    scale_x = original_width / resized_width
    scale_y = original_height / resized_height
    return (
        int(round(crop_left * scale_x)),
        int(round(crop_top * scale_y)),
        int(round(crop_right * scale_x)),
        int(round(crop_bottom * scale_y)),
    )


def compute_letterbox_geometry(original_size, target_size):
    width, height = original_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {original_size}")

    scale = min(target_size / width, target_size / height)
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))
    pad_left = (target_size - resized_width) // 2
    pad_top = (target_size - resized_height) // 2
    pad_right = target_size - resized_width - pad_left
    pad_bottom = target_size - resized_height - pad_top
    return {
        "resized_size": (resized_width, resized_height),
        "padding": (pad_left, pad_top, pad_right, pad_bottom),
        "content_box": (
            pad_left,
            pad_top,
            pad_left + resized_width,
            pad_top + resized_height,
        ),
    }


def letterbox_image(image, target_size, fill=(0, 0, 0)):
    from PIL import Image

    geometry = compute_letterbox_geometry(image.size, target_size)
    resized = image.resize(geometry["resized_size"], resample=Image.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), fill)
    canvas.paste(resized, geometry["content_box"][:2])
    return canvas


def letterbox_mask(mask, target_size):
    from PIL import Image

    geometry = compute_letterbox_geometry(mask.size, target_size)
    resized = mask.resize(geometry["resized_size"], resample=Image.NEAREST)
    canvas = Image.new("L", (target_size, target_size), 0)
    canvas.paste(resized, geometry["content_box"][:2])
    return canvas


def prepare_patchcore_imports(patchcore_root):
    patchcore_src = Path(patchcore_root) / "src"
    if not patchcore_src.exists():
        raise FileNotFoundError(f"PatchCore src directory does not exist: {patchcore_src}")
    sys.path.insert(0, str(patchcore_src))


def make_dataloader(image_paths, resize, imagesize, batch_size, num_workers, preprocess):
    import torch
    from torchvision import transforms

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    if preprocess == "center_crop":
        transform_img = transforms.Compose(
            [
                transforms.Resize(resize),
                transforms.CenterCrop(imagesize),
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ]
        )
    elif preprocess == "letterbox":
        transform_img = transforms.Compose(
            [
                transforms.Lambda(lambda image: letterbox_image(image, imagesize)),
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ]
        )
    else:
        raise ValueError(f"Unsupported preprocess mode: {preprocess}")
    dataset = FolderImageDataset(image_paths, transform_img, imagesize)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def transform_mask_to_model(mask_path, resize, imagesize, preprocess):
    from PIL import Image

    mask = Image.open(mask_path).convert("L")
    if preprocess == "center_crop":
        resized_size = compute_resized_size(mask.size, resize)
        mask = mask.resize(resized_size, resample=Image.NEAREST)
        left = int(round((resized_size[0] - imagesize) / 2.0))
        top = int(round((resized_size[1] - imagesize) / 2.0))
        return mask.crop((left, top, left + imagesize, top + imagesize))
    if preprocess == "letterbox":
        return letterbox_mask(mask, imagesize)
    raise ValueError(f"Unsupported preprocess mode: {preprocess}")


def build_patchcore(imagesize, args, device):
    import patchcore.backbones
    import patchcore.common
    import patchcore.patchcore
    import patchcore.sampler

    backbone = patchcore.backbones.load(args.backbone)
    backbone.name = args.backbone
    backbone.seed = None

    sampler = patchcore.sampler.ApproximateGreedyCoresetSampler(
        args.coreset_percentage, device
    )
    patchcore_model = patchcore.patchcore.PatchCore(device)
    patchcore_model.load(
        backbone=backbone,
        layers_to_extract_from=args.layers,
        device=device,
        input_shape=(3, imagesize, imagesize),
        pretrain_embed_dimension=args.pretrain_embed_dimension,
        target_embed_dimension=args.target_embed_dimension,
        patchsize=args.patchsize,
        featuresampler=sampler,
        anomaly_scorer_num_nn=args.anomaly_scorer_num_nn,
        nn_method=patchcore.common.FaissNN(args.faiss_on_gpu, args.faiss_num_workers),
    )
    return patchcore_model


def extract_false_positive_features(model, args, device):
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms

    if args.false_positive_masks is None:
        return None

    fp_image_dir = args.false_positive_images or args.test_images
    pairs = find_false_positive_pairs(args.false_positive_masks, fp_image_dir)
    if not pairs:
        LOGGER.warning("No false-positive annotation pairs found.")
        return None

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    if args.preprocess == "center_crop":
        image_transform = transforms.Compose(
            [
                transforms.Resize(args.resize),
                transforms.CenterCrop(args.imagesize),
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ]
        )
    else:
        image_transform = transforms.Compose(
            [
                transforms.Lambda(lambda image: letterbox_image(image, args.imagesize)),
                transforms.ToTensor(),
                transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
            ]
        )

    selected_features = []
    for image_path, mask_path in pairs:
        image = Image.open(image_path).convert("RGB")
        image_tensor = image_transform(image).unsqueeze(0).to(torch.float).to(device)
        features, patch_shapes = model._embed(image_tensor, provide_patch_shapes=True)
        features = np.asarray(features)
        patch_h, patch_w = patch_shapes[0]

        mask = transform_mask_to_model(
            mask_path, args.resize, args.imagesize, args.preprocess
        )
        patch_mask = mask.resize((patch_w, patch_h), resample=Image.NEAREST)
        patch_mask = np.asarray(patch_mask) > args.false_positive_mask_threshold
        if not np.any(patch_mask):
            LOGGER.warning("False-positive mask contains no selected patches: %s", mask_path)
            continue

        selected_features.append(features.reshape(1, patch_h, patch_w, -1)[0][patch_mask])

    if not selected_features:
        LOGGER.warning("False-positive masks did not select any patch features.")
        return None

    fp_features = np.concatenate(selected_features, axis=0)
    if args.false_positive_max_features and len(fp_features) > args.false_positive_max_features:
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(len(fp_features), args.false_positive_max_features, replace=False)
        fp_features = fp_features[keep]
    LOGGER.info("False-positive feature bank patches: %d", len(fp_features))
    return fp_features


def predict_with_false_positive_suppression(model, dataloader, fp_features, args):
    import numpy as np
    import torch

    if fp_features is not None:
        import patchcore.common

        fp_nn = patchcore.common.FaissNN(False, args.faiss_num_workers)
    else:
        fp_nn = None

    predictions = []
    all_fp_distances = []
    for batch in dataloader:
        images = batch["image"]
        batchsize = images.shape[0]
        features, patch_shapes = model._embed(
            images.to(torch.float).to(model.device), provide_patch_shapes=True
        )
        features = np.asarray(features)
        patch_h, patch_w = patch_shapes[0]
        patch_scores = model.anomaly_scorer.predict([features])[0]

        fp_distances = None
        if fp_features is not None:
            fp_distances = fp_nn.run(1, features, fp_features)[0].reshape(-1)
            all_fp_distances.extend(fp_distances.tolist())

        predictions.append(
            {
                "patch_scores": patch_scores.reshape(batchsize, patch_h, patch_w),
                "fp_distances": None
                if fp_distances is None
                else fp_distances.reshape(batchsize, patch_h, patch_w),
            }
        )

    fp_radius = args.false_positive_radius
    if fp_features is not None and fp_radius is None:
        fp_radius = choose_fp_radius(
            all_fp_distances, args.false_positive_radius_percentile
        )
        LOGGER.info("Auto false-positive suppression radius: %.6f", fp_radius)

    scores = []
    segmentations = []
    for prediction in predictions:
        patch_scores = prediction["patch_scores"]
        if fp_features is not None:
            patch_scores = suppress_false_positive_patch_scores(
                patch_scores,
                prediction["fp_distances"],
                fp_radius,
                args.false_positive_min_factor,
            )
        for image_patch_scores in patch_scores:
            scores.append(float(np.max(image_patch_scores)))
        segmentations.extend(model.anomaly_segmentor.convert_to_segmentation(patch_scores))

    return scores, segmentations


def center_crop_resized_image(image, resize, crop_size):
    from PIL import Image

    resized_size = compute_resized_size(image.size, resize)
    resized = image.resize(resized_size, resample=Image.BILINEAR)
    left = int(round((resized_size[0] - crop_size) / 2.0))
    top = int(round((resized_size[1] - crop_size) / 2.0))
    return resized.crop((left, top, left + crop_size, top + crop_size))


def save_center_crop_heatmap(
    image, heatmap, output_heatmap_dir, output_overlay_dir, output_model_dir, stem, suffix, resize, crop_size, alpha
):
    from PIL import Image

    crop_box = compute_center_crop_box_in_original(
        image.size, resize=resize, crop_size=crop_size
    )
    crop_width = crop_box[2] - crop_box[0]
    crop_height = crop_box[3] - crop_box[1]
    heatmap_for_original = heatmap.resize(
        (crop_width, crop_height), resample=Image.BILINEAR
    )

    heatmap_canvas = Image.new("RGB", image.size)
    heatmap_canvas.paste(heatmap_for_original, crop_box)

    overlay = image.copy()
    original_crop = image.crop(crop_box)
    blended_crop = Image.blend(original_crop, heatmap_for_original, alpha=alpha)
    overlay.paste(blended_crop, crop_box)

    model_crop = center_crop_resized_image(image, resize, crop_size)
    model_overlay = Image.blend(model_crop, heatmap, alpha=alpha)

    heatmap_canvas.save(output_heatmap_dir / f"{stem}{suffix}")
    overlay.save(output_overlay_dir / f"{stem}{suffix}")
    model_overlay.save(output_model_dir / f"{stem}{suffix}")


def save_letterbox_heatmap(
    image, heatmap, output_heatmap_dir, output_overlay_dir, output_model_dir, stem, suffix, target_size, alpha
):
    from PIL import Image

    geometry = compute_letterbox_geometry(image.size, target_size)
    content_heatmap = heatmap.crop(geometry["content_box"])
    heatmap_for_original = content_heatmap.resize(image.size, resample=Image.BILINEAR)
    overlay = Image.blend(image, heatmap_for_original, alpha=alpha)
    model_overlay = Image.blend(letterbox_image(image, target_size), heatmap, alpha=alpha)

    heatmap_for_original.save(output_heatmap_dir / f"{stem}{suffix}")
    overlay.save(output_overlay_dir / f"{stem}{suffix}")
    model_overlay.save(output_model_dir / f"{stem}{suffix}")


def save_heatmap_outputs(
    output_dir,
    image_paths,
    scores,
    segmentations,
    resize,
    crop_size,
    preprocess,
    alpha=0.45,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.cm as cm
    import numpy as np
    from PIL import Image

    heatmap_dir = Path(output_dir) / "heatmaps"
    overlay_dir = Path(output_dir) / "overlays"
    model_overlay_dir = Path(output_dir) / "model_overlays"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    model_overlay_dir.mkdir(parents=True, exist_ok=True)

    normalized_segmentations = normalize(np.asarray(segmentations).reshape(len(segmentations), -1))
    normalized_segmentations = normalized_segmentations.reshape(np.asarray(segmentations).shape)

    for image_path, score, segmentation in zip(
        image_paths, scores, normalized_segmentations
    ):
        image = Image.open(image_path).convert("RGB")
        heatmap = Image.fromarray(np.uint8(cm.jet(segmentation)[..., :3] * 255))
        stem = Path(image_path).stem
        suffix = f"_score_{float(score):.4f}.png"
        if preprocess == "center_crop":
            save_center_crop_heatmap(
                image,
                heatmap,
                heatmap_dir,
                overlay_dir,
                model_overlay_dir,
                stem,
                suffix,
                resize,
                crop_size,
                alpha,
            )
        elif preprocess == "letterbox":
            save_letterbox_heatmap(
                image,
                heatmap,
                heatmap_dir,
                overlay_dir,
                model_overlay_dir,
                stem,
                suffix,
                crop_size,
                alpha,
            )
        else:
            raise ValueError(f"Unsupported preprocess mode: {preprocess}")


def run_inference(args):
    import numpy as np
    import torch

    import patchcore.utils

    train_images = collect_images(args.train_good)
    test_images = collect_images(args.test_images)
    if not train_images:
        raise ValueError(f"No training images found in {args.train_good}")
    if not test_images:
        raise ValueError(f"No test images found in {args.test_images}")

    patchcore.utils.fix_seeds(args.seed)
    device = torch.device(f"cuda:{args.gpu}") if args.gpu >= 0 and torch.cuda.is_available() else torch.device("cpu")
    LOGGER.info("Using device: %s", device)
    LOGGER.info("Training normal images: %d", len(train_images))
    LOGGER.info("Testing no-label images: %d", len(test_images))

    train_loader = make_dataloader(
        train_images,
        args.resize,
        args.imagesize,
        args.batch_size,
        args.num_workers,
        args.preprocess,
    )
    test_loader = make_dataloader(
        test_images,
        args.resize,
        args.imagesize,
        args.batch_size,
        args.num_workers,
        args.preprocess,
    )

    model = build_patchcore(args.imagesize, args, device)
    model.fit(train_loader)
    fp_features = extract_false_positive_features(model, args, device)
    scores, segmentations = predict_with_false_positive_suppression(
        model, test_loader, fp_features, args
    )

    scores = np.asarray(scores, dtype=float)
    normalized_scores = normalize(scores)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_scores_csv(args.output_dir / "scores.csv", test_images, scores, normalized_scores)
    save_heatmap_outputs(
        args.output_dir,
        test_images,
        normalized_scores,
        segmentations,
        resize=args.resize,
        crop_size=args.imagesize,
        preprocess=args.preprocess,
        alpha=args.overlay_alpha,
    )
    return args.output_dir


def parse_args(argv=None):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(
        description="Train PatchCore on good tunnel images and export no-label anomaly heatmaps."
    )
    parser.add_argument("--patchcore_root", type=Path, default=DEFAULT_PATCHCORE_ROOT)
    parser.add_argument("--train_good", type=Path, default=DEFAULT_TRAIN_GOOD)
    parser.add_argument("--test_images", type=Path, default=DEFAULT_TEST_IMAGES)
    parser.add_argument(
        "--output_dir", type=Path, default=DEFAULT_OUTPUT_ROOT / timestamp
    )
    parser.add_argument("--gpu", type=int, default=0, help="Use -1 for CPU.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resize", type=int, default=366)
    parser.add_argument("--imagesize", type=int, default=320)
    parser.add_argument(
        "--preprocess",
        choices=["letterbox", "center_crop"],
        default="letterbox",
        help="letterbox keeps the full frame; center_crop matches the original PatchCore example.",
    )
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--backbone", type=str, default="wideresnet50")
    parser.add_argument("--layers", nargs="+", default=["layer2", "layer3"])
    parser.add_argument("--pretrain_embed_dimension", type=int, default=1024)
    parser.add_argument("--target_embed_dimension", type=int, default=1024)
    parser.add_argument("--patchsize", type=int, default=3)
    parser.add_argument("--anomaly_scorer_num_nn", type=int, default=1)
    parser.add_argument("--coreset_percentage", type=float, default=0.1)
    parser.add_argument("--faiss_on_gpu", action="store_true")
    parser.add_argument("--faiss_num_workers", type=int, default=4)
    parser.add_argument("--overlay_alpha", type=float, default=0.45)
    parser.add_argument(
        "--false_positive_masks",
        type=Path,
        default=None,
        help="Directory of binary masks marking known false-positive regions.",
    )
    parser.add_argument(
        "--false_positive_images",
        type=Path,
        default=None,
        help="Image directory matching false-positive masks by filename stem. Defaults to --test_images.",
    )
    parser.add_argument("--false_positive_mask_threshold", type=int, default=1)
    parser.add_argument("--false_positive_max_features", type=int, default=5000)
    parser.add_argument(
        "--false_positive_radius",
        type=float,
        default=None,
        help="Nearest-distance radius for suppressing FP-like patches. Auto if omitted.",
    )
    parser.add_argument("--false_positive_radius_percentile", type=float, default=10.0)
    parser.add_argument("--false_positive_min_factor", type=float, default=0.15)
    return parser.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    prepare_patchcore_imports(args.patchcore_root)
    output_dir = run_inference(args)
    LOGGER.info("Saved outputs to: %s", output_dir)


if __name__ == "__main__":
    main()

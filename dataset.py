"""Custom PyTorch Dataset for COCO detection JSON + OpenCV preprocessing.

Geometry conventions (important for correctness):
  * Boxes are [x1, y1, x2, y2] in *continuous* pixel coordinates, i.e. pixel
    ``i`` covers the interval [i, i + 1). This matches the COCO convention.
  * Every geometric step (letterbox resize, flip, random affine) is a 3x3
    matrix in continuous coordinates. The matrices are multiplied into ONE
    matrix that is applied to the boxes and polygons exactly, while the image
    is warped with the matching OpenCV matrix. OpenCV indexes pixel *centres*
    at integers, so ``to_cv_matrix`` shifts by half a pixel.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_VALUE = 114  # gray used for letterbox padding / empty warp borders


# --------------------------------------------------------------------------
# 3x3 matrices in continuous pixel coordinates
# --------------------------------------------------------------------------
def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def scaling(sx: float, sy: float) -> np.ndarray:
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=np.float64)


def hflip_matrix(width: float) -> np.ndarray:
    return np.array([[-1, 0, width], [0, 1, 0], [0, 0, 1]], dtype=np.float64)


def affine_about_center(
    size: int,
    angle_deg: float,
    zoom: float,
    shear_deg: float,
    shift_x: float,
    shift_y: float,
) -> np.ndarray:
    """Rotation + zoom + shear about the image centre, then a translation."""
    c = size / 2.0
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    shear = np.array([[1, np.tan(np.deg2rad(shear_deg)), 0], [0, 1, 0], [0, 0, 1]])
    return (
        translation(shift_x, shift_y)
        @ translation(c, c)
        @ rot
        @ shear
        @ scaling(zoom, zoom)
        @ translation(-c, -c)
    )


def to_cv_matrix(m: np.ndarray) -> np.ndarray:
    """Convert a continuous-coordinate matrix to OpenCV's 2x3 pixel-centre form.

    index = continuous - 0.5, so M_cv = T(-0.5) @ M @ T(+0.5).
    """
    return (translation(-0.5, -0.5) @ m @ translation(0.5, 0.5))[:2]


def apply_to_points(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Apply a 3x3 matrix to an (..., 2) array of points."""
    pts = np.asarray(points, dtype=np.float64)
    return pts @ m[:2, :2].T + m[:2, 2]


def transform_boxes(
    boxes: np.ndarray,
    m: np.ndarray,
    size: int,
    min_visible: float = 0.3,
    min_size: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform xyxy boxes by ``m``; return clipped boxes and a keep mask.

    The four corners are transformed and the axis-aligned bound is taken
    (exact for flips/scales/translations, a slightly larger box for rotation
    and shear). Boxes that end up mostly outside the canvas, or tiny, are
    dropped.
    """
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float64), np.zeros(0, dtype=bool)
    b = np.asarray(boxes, dtype=np.float64)
    corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)
    moved = apply_to_points(corners, m)  # (N, 4, 2)
    lo, hi = moved.min(axis=1), moved.max(axis=1)
    full_area = np.prod(hi - lo, axis=1)
    lo_c, hi_c = np.clip(lo, 0, size), np.clip(hi, 0, size)
    wh = hi_c - lo_c
    visible = np.prod(wh, axis=1) / np.maximum(full_area, 1e-9)
    keep = (visible >= min_visible) & (wh[:, 0] >= min_size) & (wh[:, 1] >= min_size)
    return np.concatenate([lo_c, hi_c], axis=1)[keep], keep


def transform_polygons(polygons: list[np.ndarray], m: np.ndarray) -> list[np.ndarray]:
    """Transform each (K, 2) polygon exactly (affine maps preserve polygons)."""
    return [apply_to_points(p, m) for p in polygons]


# --------------------------------------------------------------------------
# Preprocessing pipeline: letterbox resize -> flip -> affine -> normalise
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AugConfig:
    max_rotate: float = 10.0
    zoom_range: tuple[float, float] = (0.75, 1.25)
    max_translate: float = 0.10  # fraction of the canvas size
    max_shear: float = 5.0
    hflip_p: float = 0.5
    color_jitter: bool = True
    min_visible: float = 0.3


def letterbox_params(width: int, height: int, size: int) -> tuple[int, int, int, int]:
    """Aspect-preserving resize target and integer padding offsets."""
    scale = size / max(width, height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    return new_w, new_h, (size - new_w) // 2, (size - new_h) // 2


def sample_extra_matrix(size: int, cfg: AugConfig, rng: np.random.Generator):
    """Random flip + affine as one 3x3 matrix on the letterboxed canvas."""
    m = np.eye(3)
    if rng.random() < cfg.hflip_p:
        m = hflip_matrix(size) @ m
    aff = affine_about_center(
        size,
        angle_deg=rng.uniform(-cfg.max_rotate, cfg.max_rotate),
        zoom=rng.uniform(*cfg.zoom_range),
        shear_deg=rng.uniform(-cfg.max_shear, cfg.max_shear),
        shift_x=rng.uniform(-cfg.max_translate, cfg.max_translate) * size,
        shift_y=rng.uniform(-cfg.max_translate, cfg.max_translate) * size,
    )
    return aff @ m


def color_jitter(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Brightness/contrast jitter (does not move any pixels, boxes unaffected)."""
    alpha, beta = rng.uniform(0.7, 1.3), rng.uniform(-25, 25)
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def preprocess_sample(
    image: np.ndarray,
    boxes: np.ndarray,
    polygons: list[list[np.ndarray]],
    size: int,
    train: bool,
    cfg: AugConfig,
    rng: np.random.Generator | None,
) -> dict:
    """Resize/augment one RGB uint8 image and move boxes+polygons with it.

    Returns a dict with the uint8 canvas, transformed boxes, the boolean
    ``keep`` mask (which input annotations survived) and the final matrix.
    """
    height, width = image.shape[:2]
    new_w, new_h, pad_x, pad_y = letterbox_params(width, height, size)
    interp = cv2.INTER_AREA if new_w < width else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    extra = np.eye(3)
    if train:
        assert rng is not None, "an RNG is required for training augmentation"
        if cfg.color_jitter:
            resized = color_jitter(resized, rng)
        extra = sample_extra_matrix(size, cfg, rng)

    # one warp applies padding + flip + affine, avoiding repeated resampling
    canvas_from_resized = extra @ translation(pad_x, pad_y)
    canvas = cv2.warpAffine(
        resized,
        to_cv_matrix(canvas_from_resized),
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(PAD_VALUE,) * 3,
    )
    canvas_from_original = (
        extra @ translation(pad_x, pad_y) @ scaling(new_w / width, new_h / height)
    )
    min_visible = cfg.min_visible if train else 0.0
    new_boxes, keep = transform_boxes(
        boxes, canvas_from_original, size, min_visible, min_size=1.0
    )
    new_polys = [
        transform_polygons(p, canvas_from_original) for p, k in zip(polygons, keep) if k
    ]
    return {
        "image": canvas,
        "boxes": new_boxes,
        "keep": keep,
        "polygons": new_polys,
        "matrix": canvas_from_original,
    }


def normalize_image(image_rgb: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 RGB -> float32 3xHxW, scaled to [0,1] then mean/std."""
    x = image_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Inverse of ``normalize_image`` (for logging sample images)."""
    x = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    x = x * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def draw_boxes(image_rgb, boxes, labels, class_names, scores=None) -> np.ndarray:
    """Draw xyxy boxes on a copy of an RGB uint8 image."""
    out = np.ascontiguousarray(image_rgb).copy()
    palette = [(255, 80, 80), (80, 200, 120), (80, 140, 255), (255, 200, 60)]
    for i, (box, lab) in enumerate(zip(boxes, labels)):
        color = palette[int(lab) % len(palette)]
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = class_names[int(lab)]
        if scores is not None:
            text += f" {scores[i]:.2f}"
        cv2.putText(
            out, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
        )
    return out


# --------------------------------------------------------------------------
# COCO parsing + Dataset
# --------------------------------------------------------------------------
def parse_coco(annotation_file: str | Path) -> dict:
    """Read a COCO detection JSON into per-image records (no pycocotools).

    Returns {'class_names': [...], 'records': [ {image_id, file_name, width,
    height, boxes (N,4 xyxy), labels (N,), polygons (list of list of (K,2))} ]}
    with category ids remapped to contiguous 0..C-1 labels.
    """
    data = json.loads(Path(annotation_file).read_text())
    cats = sorted(data["categories"], key=lambda c: c["id"])
    cat_to_label = {c["id"]: i for i, c in enumerate(cats)}

    anns_by_image = defaultdict(list)
    for ann in data["annotations"]:
        if not ann.get("iscrowd", 0):
            anns_by_image[ann["image_id"]].append(ann)

    records = []
    for img in sorted(data["images"], key=lambda im: im["id"]):
        width, height = img["width"], img["height"]
        boxes, labels, polygons = [], [], []
        for ann in anns_by_image.get(img["id"], []):
            x, y, w, h = ann["bbox"]  # COCO: [x, y, width, height]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(width), x + w), min(float(height), y + h)
            if x2 - x1 <= 0 or y2 - y1 <= 0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(cat_to_label[ann["category_id"]])
            seg = ann.get("segmentation")
            polygons.append(
                [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in seg]
                if isinstance(seg, list)
                else []
            )
        records.append(
            {
                "image_id": img["id"],
                "file_name": img["file_name"],
                "width": width,
                "height": height,
                "boxes": np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
                "labels": np.asarray(labels, dtype=np.int64),
                "polygons": polygons,
            }
        )
    return {"class_names": [c["name"] for c in cats], "records": records}


def split_indices(n: int, val_fraction: float, seed: int) -> tuple[list, list]:
    """Reproducible train/val split of ``range(n)``."""
    order = np.random.default_rng(seed).permutation(n).tolist()
    n_val = max(1, int(round(n * val_fraction)))
    return sorted(order[n_val:]), sorted(order[:n_val])


class CocoDetectionDataset(Dataset):
    """Yields dicts: image (3,S,S) float, boxes (N,4) xyxy px, labels (N,)."""

    def __init__(
        self,
        annotation_file: str | Path,
        image_dir: str | Path,
        image_size: int = 256,
        train: bool = False,
        indices: list[int] | None = None,
        aug: AugConfig | None = None,
        seed: int = 0,
        return_polygons: bool = False,
    ) -> None:
        parsed = parse_coco(annotation_file)
        self.class_names: list[str] = parsed["class_names"]
        records = parsed["records"]
        self.records = records if indices is None else [records[i] for i in indices]
        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.train = train
        self.aug = aug or AugConfig()
        self.seed = seed
        self.epoch = 0
        self.return_polygons = return_polygons

    def set_epoch(self, epoch: int) -> None:
        """Augmentations differ per epoch but stay reproducible."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def load_image(self, rec: dict) -> np.ndarray:
        path = self.image_dir / rec["file_name"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"could not read image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        # RNG depends only on (seed, epoch, idx) -> independent of worker count
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        out = preprocess_sample(
            self.load_image(rec),
            rec["boxes"],
            rec["polygons"],
            self.image_size,
            self.train,
            self.aug,
            rng,
        )
        sample = {
            "image": normalize_image(out["image"]),
            "boxes": torch.from_numpy(out["boxes"]).float().reshape(-1, 4),
            "labels": torch.from_numpy(rec["labels"][out["keep"]]).long(),
            "image_id": rec["image_id"],
        }
        if self.return_polygons:
            sample["polygons"] = out["polygons"]
        return sample


def collate_fn(batch: list[dict]) -> dict:
    """Stack images; keep variable-length targets as lists."""
    return {
        "images": torch.stack([b["image"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "image_ids": [b["image_id"] for b in batch],
    }

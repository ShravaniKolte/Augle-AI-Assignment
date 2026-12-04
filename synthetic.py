"""Synthetic COCO dataset for offline smoke tests (NOT the real dataset).

Class 0 "robotic arm" = large blue-ish rectangle, class 1 "gripper" = small
red square, on noisy gray backgrounds. A few tiny boxes and an intentional
class imbalance are injected so the Phase-3 auditor has something to find.

    python -m tests.synthetic --out data_synth --n 60
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import collect_and_annotate as ca

CLASS_NAMES = ["robotic arm", "gripper"]


def _draw_object(img, cls, rng, w, h):
    if cls == 0:
        bw, bh = int(rng.uniform(0.25, 0.5) * w), int(rng.uniform(0.2, 0.45) * h)
        color = (200, 90, 40)  # BGR -> blue-ish
    else:
        bw = bh = int(rng.uniform(0.07, 0.14) * min(w, h))
        color = (40, 40, 220)  # BGR -> red
    x1 = int(rng.uniform(0, w - bw - 1))
    y1 = int(rng.uniform(0, h - bh - 1))
    cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), color, -1)
    return [float(x1), float(y1), float(x1 + bw), float(y1 + bh)]


def make_synthetic_dataset(out_dir, n_images=60, seed=0):
    """Write images + annotations.json under ``out_dir``; return the JSON path."""
    out_dir = Path(out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sizes = [(640, 480), (800, 600), (512, 512), (700, 400)]
    records = []
    for i in range(n_images):
        w, h = sizes[i % len(sizes)]
        img = rng.integers(90, 150, size=(h, w, 3)).astype(np.uint8)
        img = cv2.GaussianBlur(img, (9, 9), 0)
        detections = []
        n_arms = int(rng.integers(1, 3))
        for _ in range(n_arms):
            box = _draw_object(img, 0, rng, w, h)
            detections.append({"class_idx": 0, "xyxy": box, "score": 0.9})
        if rng.random() < 0.35:  # grippers are rarer -> class imbalance
            box = _draw_object(img, 1, rng, w, h)
            detections.append({"class_idx": 1, "xyxy": box, "score": 0.8})
        if rng.random() < 0.08:  # suspiciously tiny box for the auditor
            x, y = float(rng.uniform(5, w - 20)), float(rng.uniform(5, h - 20))
            detections.append(
                {"class_idx": 1, "xyxy": [x, y, x + 3.0, y + 3.0], "score": 0.31}
            )
        name = f"img_{i:04d}.jpg"
        cv2.imwrite(str(image_dir / name), img)
        records.append(
            {"file_name": name, "width": w, "height": h, "detections": detections}
        )
    coco = ca.build_coco(records, CLASS_NAMES)
    errors = ca.validate_coco(coco, image_dir)
    if errors:
        raise ValueError("synthetic COCO invalid: " + "; ".join(errors[:5]))
    json_path = out_dir / "annotations.json"
    json_path.write_text(json.dumps(coco, indent=2))
    return json_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data_synth"))
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(make_synthetic_dataset(args.out, args.n, args.seed))

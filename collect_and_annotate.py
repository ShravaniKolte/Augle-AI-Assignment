"""Phase 1: scrape images with Playwright, auto-label them with Grounding DINO,
write strict COCO JSON, and validate the schema before training.

Usage:
    python collect_and_annotate.py --out data --min-images 150
    python collect_and_annotate.py --out data --skip-scrape   # re-annotate only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus

import cv2
import numpy as np
import requests
import torch
from PIL import Image
from torchvision.ops import batched_nms

LOG = logging.getLogger("collect_and_annotate")

SEED = 42
SEARCH_QUERIES = [
    "industrial robotic arm factory",
    "6 axis robot arm welding",
    "robot arm gripper pick and place",
    "articulated robot manipulator assembly line",
    "KUKA ABB FANUC robot arm",
]
CATEGORIES = ["robotic arm", "gripper"]  # text prompts == COCO category names
BING_URL = "https://www.bing.com/images/search?q={q}&form=HDRSC3"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


# --------------------------------------------------------------------------
# Step 1: browser automation
# --------------------------------------------------------------------------
def scrape_image_urls(
    queries: list[str], target: int, headless: bool = True
) -> list[str]:
    """Scroll Bing Images result pages with Playwright and collect full-size URLs."""
    from playwright.sync_api import sync_playwright  # lazy: heavy, scrape-only

    urls: list[str] = []
    seen: set[str] = set()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=headless)
        page = browser.new_page(user_agent=USER_AGENT)
        for query in queries:
            if len(urls) >= target:
                break
            LOG.info("Searching: %s", query)
            page.goto(
                BING_URL.format(q=quote_plus(query)),
                wait_until="commit",
                timeout=120000,
            )
            page.wait_for_selector("a.iusc", timeout=120000)
            stagnant_rounds = 0
            while stagnant_rounds < 4 and len(urls) < target:
                before = len(seen)
                raw_items = page.eval_on_selector_all(
                    "a.iusc", "els => els.map(e => e.getAttribute('m'))"
                )
                for raw in raw_items:
                    try:
                        murl = json.loads(raw)["murl"]  # original-resolution image URL
                    except (TypeError, KeyError, json.JSONDecodeError):
                        continue
                    if murl not in seen:
                        seen.add(murl)
                        urls.append(murl)
                page.mouse.wheel(0, 20000)  # trigger lazy loading of more results
                page.wait_for_timeout(1200)
                stagnant_rounds = stagnant_rounds + 1 if len(seen) == before else 0
        browser.close()
    LOG.info("Collected %d candidate URLs", len(urls))
    return urls


def download_images(
    urls: list[str], out_dir: Path, limit: int, min_side: int
) -> list[Path]:
    """Download, decode-check, size-filter and de-duplicate images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    hashes: set[str] = set()
    for url in urls:
        if len(saved) >= limit:
            break
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=15)
            resp.raise_for_status()
        except requests.RequestException:
            continue
        image = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        height, width = image.shape[:2]
        if min(height, width) < min_side:
            continue
        digest = hashlib.md5(resp.content).hexdigest()
        if digest in hashes:
            continue
        hashes.add(digest)
        path = out_dir / f"img_{len(saved):04d}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved.append(path)
    LOG.info("Saved %d valid images to %s", len(saved), out_dir)
    return saved


# --------------------------------------------------------------------------
# Step 2: zero-shot auto-labeling
# --------------------------------------------------------------------------
class GroundingDinoAnnotator:
    """Wraps Grounding DINO (HuggingFace) to produce class-wise bounding boxes."""

    def __init__(
        self,
        model_id: str,
        categories: list[str],
        device: str,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        nms_iou: float = 0.5,
    ) -> None:
        self.categories = categories
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.nms_iou = nms_iou
        self.prompt = ". ".join(categories) + "."  # Grounding DINO expects "a. b."
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self.model.to(device).eval()

    def _post_process(self, outputs, input_ids, height: int, width: int) -> dict:
        kwargs = {
            "text_threshold": self.text_threshold,
            "target_sizes": [(height, width)],
        }
        try:  # newer transformers
            return self.processor.post_process_grounded_object_detection(
                outputs, input_ids, threshold=self.box_threshold, **kwargs
            )[0]
        except TypeError:  # older transformers
            return self.processor.post_process_grounded_object_detection(
                outputs, input_ids, box_threshold=self.box_threshold, **kwargs
            )[0]

    def _label_to_class(self, label: str) -> int | None:
        label = label.lower()
        for idx, name in enumerate(self.categories):
            if name in label:
                return idx
        return None

    @torch.inference_mode()
    def detect(self, image_path: Path) -> dict:
        """Return {'width', 'height', 'detections': [{class_idx, xyxy, score}]}."""
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        inputs = self.processor(images=image, text=self.prompt, return_tensors="pt")
        inputs = inputs.to(self.device)
        outputs = self.model(**inputs)
        result = self._post_process(outputs, inputs.input_ids, height, width)

        labels = result.get("text_labels", result["labels"])
        boxes, scores, classes = [], [], []
        for box, score, label in zip(result["boxes"], result["scores"], labels):
            class_idx = self._label_to_class(str(label))
            if class_idx is None:
                continue
            x1, y1, x2, y2 = box.tolist()
            x1, x2 = max(0.0, x1), min(float(width), x2)  # clip to image
            y1, y2 = max(0.0, y1), min(float(height), y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            boxes.append([x1, y1, x2, y2])
            scores.append(float(score))
            classes.append(class_idx)

        detections = []
        if boxes:
            keep = batched_nms(
                torch.tensor(boxes),
                torch.tensor(scores),
                torch.tensor(classes),
                self.nms_iou,
            )
            detections = [
                {"class_idx": classes[i], "xyxy": boxes[i], "score": scores[i]}
                for i in keep.tolist()
            ]
        return {"width": width, "height": height, "detections": detections}


# --------------------------------------------------------------------------
# Step 3: COCO JSON construction + validation
# --------------------------------------------------------------------------
def build_coco(records: list[dict], categories: list[str]) -> dict:
    """Convert per-image detections into a COCO detection dict (bbox = [x, y, w, h])."""
    coco = {
        "info": {
            "description": "Auto-labeled robotic arm dataset (Grounding DINO)",
            "version": "1.0",
            "date_created": datetime.now(timezone.utc).isoformat(),
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": i + 1, "name": name, "supercategory": "robot"}
            for i, name in enumerate(categories)
        ],
    }
    ann_id = 1
    for image_id, rec in enumerate(records, start=1):
        coco["images"].append(
            {
                "id": image_id,
                "file_name": rec["file_name"],
                "width": rec["width"],
                "height": rec["height"],
            }
        )
        for det in rec["detections"]:
            x1, y1, x2, y2 = det["xyxy"]
            w, h = x2 - x1, y2 - y1
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": det["class_idx"] + 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                    "segmentation": [],
                    "score": round(
                        det["score"], 4
                    ),  # extra field, ignored by COCO tools
                }
            )
            ann_id += 1
    return coco


def validate_coco(coco: dict, image_dir: Path) -> list[str]:
    """Check required keys, unique ids, referential integrity and box geometry."""
    errors: list[str] = []
    for key in ("images", "annotations", "categories"):
        if key not in coco:
            return [f"missing top-level key: {key}"]

    image_ids = [im["id"] for im in coco["images"]]
    cat_ids = {c["id"] for c in coco["categories"]}
    if len(set(image_ids)) != len(image_ids):
        errors.append("duplicate image ids")
    if len({a["id"] for a in coco["annotations"]}) != len(coco["annotations"]):
        errors.append("duplicate annotation ids")

    sizes = {}
    for im in coco["images"]:
        for field in ("id", "file_name", "width", "height"):
            if field not in im:
                errors.append(f"image {im.get('id')} missing '{field}'")
        sizes[im["id"]] = (im.get("width", 0), im.get("height", 0))
        if not (image_dir / im.get("file_name", "")).is_file():
            errors.append(f"image file not found: {im.get('file_name')}")

    for ann in coco["annotations"]:
        aid = ann.get("id")
        if ann.get("image_id") not in sizes:
            errors.append(f"ann {aid}: unknown image_id")
            continue
        if ann.get("category_id") not in cat_ids:
            errors.append(f"ann {aid}: unknown category_id")
        if ann.get("iscrowd") not in (0, 1):
            errors.append(f"ann {aid}: iscrowd must be 0 or 1")
        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            errors.append(f"ann {aid}: bbox must be [x, y, w, h]")
            continue
        x, y, w, h = bbox
        img_w, img_h = sizes[ann["image_id"]]
        if w <= 0 or h <= 0:
            errors.append(f"ann {aid}: non-positive box size")
        if x < 0 or y < 0 or x + w > img_w + 0.5 or y + h > img_h + 0.5:
            errors.append(f"ann {aid}: box outside image bounds")
        if abs(ann.get("area", -1) - w * h) > 0.05 * max(w * h, 1):
            errors.append(f"ann {aid}: area does not match w*h")
    return errors


def crosscheck_with_pycocotools(json_path: Path) -> None:
    """Independent check: the reference COCO API must be able to load the file."""
    from pycocotools.coco import COCO

    api = COCO(str(json_path))
    LOG.info(
        "pycocotools loaded %d images, %d annotations", len(api.imgs), len(api.anns)
    )


# --------------------------------------------------------------------------
# Pipeline entry point
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--min-images", type=int, default=150)
    p.add_argument("--min-side", type=int, default=600, help="min image side in px")
    p.add_argument("--model-id", default="IDEA-Research/grounding-dino-tiny")
    p.add_argument("--box-threshold", type=float, default=0.35)
    p.add_argument("--text-threshold", type=float, default=0.25)
    p.add_argument("--skip-scrape", action="store_true")
    p.add_argument("--headed", action="store_true", help="show the browser window")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    image_dir = args.out / "images"
    if not args.skip_scrape:
        # over-collect: some URLs fail, some images have no detections
        urls = scrape_image_urls(
            SEARCH_QUERIES, target=args.min_images * 3, headless=not args.headed
        )
        download_images(
            urls, image_dir, limit=int(args.min_images * 1.5), min_side=args.min_side
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    annotator = GroundingDinoAnnotator(
        args.model_id, CATEGORIES, device, args.box_threshold, args.text_threshold
    )
    records = []
    for path in sorted(image_dir.glob("*.jpg")):
        result = annotator.detect(path)
        if result["detections"]:  # drop images with no detections
            records.append({"file_name": path.name, **result})
    LOG.info("%d images kept after auto-labeling", len(records))
    if len(records) < args.min_images:
        LOG.warning(
            "Only %d labeled images (< %d). Scrape more or lower " "--box-threshold.",
            len(records),
            args.min_images,
        )

    coco = build_coco(records, CATEGORIES)
    errors = validate_coco(coco, image_dir)
    if errors:
        raise ValueError("COCO validation failed:\n" + "\n".join(errors[:20]))

    json_path = args.out / "annotations.json"
    json_path.write_text(json.dumps(coco, indent=2))
    crosscheck_with_pycocotools(json_path)
    LOG.info(
        "Wrote %s (%d annotations). Schema valid - ready for Phase 2.",
        json_path,
        len(coco["annotations"]),
    )


if __name__ == "__main__":
    main()

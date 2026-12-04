import json

import numpy as np
import torch
from torch.utils.data import DataLoader

import collect_and_annotate as ca
import dataset as ds


def test_parse_coco_converts_xywh_to_xyxy(synth):
    json_path, _ = synth
    raw = json.loads(json_path.read_text())
    parsed = ds.parse_coco(json_path)
    ann = raw["annotations"][0]
    rec = next(r for r in parsed["records"] if r["image_id"] == ann["image_id"])
    x, y, w, h = ann["bbox"]
    assert np.allclose(rec["boxes"][0], [x, y, x + w, y + h], atol=1e-6)
    assert parsed["class_names"] == ["robotic arm", "gripper"]
    n_boxes = sum(len(r["boxes"]) for r in parsed["records"])
    assert n_boxes == len(raw["annotations"])


def test_dataset_item_shapes_and_ranges(synth):
    json_path, image_dir = synth
    data = ds.CocoDetectionDataset(json_path, image_dir, 256, train=True)
    s = data[0]
    assert s["image"].shape == (3, 256, 256) and s["image"].dtype == torch.float32
    assert s["boxes"].shape[1] == 4 and len(s["boxes"]) == len(s["labels"])
    assert (s["boxes"] >= 0).all() and (s["boxes"] <= 256).all()
    assert (s["boxes"][:, 2] > s["boxes"][:, 0]).all()


def test_augmentation_is_reproducible_and_epoch_dependent(synth):
    json_path, image_dir = synth
    a = ds.CocoDetectionDataset(json_path, image_dir, 256, train=True, seed=3)
    b = ds.CocoDetectionDataset(json_path, image_dir, 256, train=True, seed=3)
    assert torch.equal(a[2]["image"], b[2]["image"])
    assert torch.equal(a[2]["boxes"], b[2]["boxes"])
    b.set_epoch(1)
    assert not torch.equal(a[2]["image"], b[2]["image"])


def test_eval_mode_has_no_randomness_and_keeps_all_boxes(synth):
    json_path, image_dir = synth
    data = ds.CocoDetectionDataset(json_path, image_dir, 256, train=False)
    assert torch.equal(data[1]["image"], data[1]["image"])
    for i in range(len(data)):
        assert len(data[i]["boxes"]) == len(data.records[i]["boxes"])


def test_dataloader_collate(synth):
    json_path, image_dir = synth
    data = ds.CocoDetectionDataset(json_path, image_dir, 256, train=True)
    batch = next(iter(DataLoader(data, 4, collate_fn=ds.collate_fn)))
    assert batch["images"].shape == (4, 3, 256, 256)
    assert len(batch["boxes"]) == 4 and len(batch["labels"]) == 4


def test_split_is_disjoint_and_reproducible():
    tr1, va1 = ds.split_indices(50, 0.2, 7)
    tr2, va2 = ds.split_indices(50, 0.2, 7)
    assert (tr1, va1) == (tr2, va2)
    assert not set(tr1) & set(va1) and len(tr1) + len(va1) == 50


def test_validate_coco_accepts_valid_and_catches_errors(synth):
    json_path, image_dir = synth
    coco = json.loads(json_path.read_text())
    assert ca.validate_coco(coco, image_dir) == []
    bad = json.loads(json_path.read_text())
    bad["annotations"][0]["bbox"][2] = -5  # negative width
    bad["annotations"][1]["category_id"] = 99  # unknown category
    bad["annotations"][2]["image_id"] = 10_000  # dangling image
    bad["annotations"][3]["bbox"][0] = 10_000  # outside image
    errors = ca.validate_coco(bad, image_dir)
    assert len(errors) >= 4

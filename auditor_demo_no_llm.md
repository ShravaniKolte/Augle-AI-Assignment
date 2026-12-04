# Auditor demo run

### Q: Is the dataset class-balanced? Quantify the imbalance.

**Retrieved chunks:** class_balance (0.41), smallest_boxes (0.057), lowest_confidence_labels (0.052), dataset_overview (0.032), category_gripper (0.0), category_robotic_arm (0.0)

**Tool call:** `class_distribution({})`
```json
{
  "total_annotations": 119,
  "per_class": {
    "robotic arm": {
      "count": 98,
      "share_percent": 82.4,
      "images_containing": 60
    },
    "gripper": {
      "count": 21,
      "share_percent": 17.6,
      "images_containing": 20
    }
  },
  "majority_class": "robotic arm",
  "minority_class": "gripper",
  "imbalance_ratio_majority_to_minority": 4.67
}
```

**Answer:**

(--no-llm: no model call was made)

### Q: Are there suspiciously small bounding boxes? List the worst offenders.

**Retrieved chunks:** smallest_boxes (0.313), class_balance (0.051), lowest_confidence_labels (0.033), images_16_to_20 (0.008), images_41_to_45 (0.007), images_1_to_5 (0.007)

**Tool call:** `find_small_boxes({})`
```json
{
  "rule": "relative_area < 0.001 OR min(width, height) < 8.0px",
  "n_flagged": 5,
  "n_total": 119,
  "percent_flagged": 4.2,
  "smallest": [
    {
      "annotation_id": 27,
      "file": "img_0012.jpg",
      "category": "gripper",
      "bbox_xywh": [
        73.8,
        422.6,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 2.9e-05,
      "score": 0.31
    },
    {
      "annotation_id": 66,
      "file": "img_0033.jpg",
      "category": "gripper",
      "bbox_xywh": [
        340.5,
        179.5,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 1.9e-05,
      "score": 0.31
    },
    {
      "annotation_id": 69,
      "file": "img_0034.jpg",
      "category": "gripper",
      "bbox_xywh": [
        430.3,
        127.0,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 3.4e-05,
      "score": 0.31
    },
    {
      "annotation_id": 72,
      "file": "img_0035.jpg",
      "category": "gripper",
      "bbox_xywh": [
        424.1,
        78.6,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 3.2e-05,
      "score": 0.31
    },
    {
      "annotation_id": 78,
      "file": "img_0037.jpg",
      "category": "gripper",
      "bbox_xywh": [
        459.1,
        448.0,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 1.9e-05,
      "score": 0.31
    }
  ]
}
```

**Answer:**

(--no-llm: no model call was made)

### Q: Which auto-generated labels look the least trustworthy?

**Retrieved chunks:** lowest_confidence_labels (0.301), class_balance (0.047), smallest_boxes (0.034), dataset_overview (0.0), category_gripper (0.0), category_robotic_arm (0.0)

**Tool call:** `find_low_confidence_boxes({})`
```json
{
  "rule": "score < 0.4",
  "n_flagged": 5,
  "n_scored": 119,
  "score_stats": {
    "min": 0.31,
    "p5": 0.8,
    "p25": 0.9,
    "median": 0.9,
    "p75": 0.9,
    "p95": 0.9,
    "max": 0.9,
    "mean": 0.86
  },
  "lowest": [
    {
      "annotation_id": 27,
      "file": "img_0012.jpg",
      "category": "gripper",
      "bbox_xywh": [
        73.8,
        422.6,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 2.9e-05,
      "score": 0.31
    },
    {
      "annotation_id": 66,
      "file": "img_0033.jpg",
      "category": "gripper",
      "bbox_xywh": [
        340.5,
        179.5,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 1.9e-05,
      "score": 0.31
    },
    {
      "annotation_id": 69,
      "file": "img_0034.jpg",
      "category": "gripper",
      "bbox_xywh": [
        430.3,
        127.0,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 3.4e-05,
      "score": 0.31
    },
    {
      "annotation_id": 72,
      "file": "img_0035.jpg",
      "category": "gripper",
      "bbox_xywh": [
        424.1,
        78.6,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 3.2e-05,
      "score": 0.31
    },
    {
      "annotation_id": 78,
      "file": "img_0037.jpg",
      "category": "gripper",
      "bbox_xywh": [
        459.1,
        448.0,
        3.0,
        3.0
      ],
      "area_px": 9.0,
      "relative_area": 1.9e-05,
      "score": 0.31
    }
  ]
}
```

**Answer:**

(--no-llm: no model call was made)

### Q: Summarise the training run: did the model overfit, and when did validation loss bottom out?

**Retrieved chunks:** class_balance (0.158), training_overview (0.146), epochs_5_to_9 (0.108), epochs_0_to_4 (0.106), epochs_20_to_24 (0.103), epochs_15_to_19 (0.103)

**Tool call:** `training_summary({})`
```json
{
  "epochs_logged": 25,
  "best_val_loss": 0.4709,
  "best_val_loss_epoch": 23,
  "best_val_map50": 0.9208,
  "best_val_map50_epoch": 9,
  "final_train_loss": 0.6747,
  "final_val_loss": 0.4712,
  "final_gap_val_minus_train": -0.2035,
  "val_loss_change_after_best": 0.0003,
  "epochs_after_best": 1
}
```

**Answer:**

(--no-llm: no model call was made)

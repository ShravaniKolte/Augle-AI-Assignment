"""Phase 2: custom CNN object detector, manual training loop, TensorBoard.

The model is a small CenterNet-style detector built from scratch: every
object is represented by ONE peak on a class heatmap, plus the box size and a
sub-cell centre offset predicted at that peak. No torchvision models, no
Trainer wrappers.

    python train.py --coco data/annotations.json --images data/images \
        --out runs/exp1 --epochs 60
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from dataset import (
    CocoDetectionDataset,
    collate_fn,
    denormalize_image,
    draw_boxes,
    parse_coco,
    split_indices,
)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class ConvBNAct(nn.Sequential):
    """Conv (no bias, BN follows) + BatchNorm + ReLU, size-preserving pad."""

    def __init__(self, cin, cout, k=3, stride=1, dilation=1):
        pad = dilation * (k - 1) // 2
        super().__init__(
            nn.Conv2d(cin, cout, k, stride, pad, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    """Two 3x3 convs with an identity (or 1x1 projection) skip connection."""

    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride, dilation)
        self.conv2 = nn.Sequential(
            nn.Conv2d(cout, cout, 3, 1, dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout),
        )
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )
        else:
            self.skip = nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class ArmDetectorNet(nn.Module):
    """Stride-8 backbone + three 1x1 heads (heatmap, box size, centre offset)."""

    STRIDE = 8

    def __init__(self, num_classes: int, width: int = 32):
        super().__init__()
        w = width
        self.stem = ConvBNAct(3, w, k=5, stride=2)  # stride 2, wide 5x5 view
        self.stage1 = nn.Sequential(  # stride 4
            ResidualBlock(w, 2 * w, stride=2), ResidualBlock(2 * w, 2 * w)
        )
        self.stage2 = nn.Sequential(  # stride 8
            ResidualBlock(2 * w, 4 * w, stride=2), ResidualBlock(4 * w, 4 * w)
        )
        self.stage3 = nn.Sequential(  # stride 8, dilated: bigger context
            ResidualBlock(4 * w, 4 * w, dilation=2),
            ResidualBlock(4 * w, 4 * w, dilation=2),
        )
        self.heat_head = self._head(4 * w, 2 * w, num_classes)
        self.size_head = self._head(4 * w, 2 * w, 2)
        self.offset_head = self._head(4 * w, 2 * w, 2)
        self._init_weights()

    @staticmethod
    def _head(cin, cmid, cout):
        return nn.Sequential(ConvBNAct(cin, cmid, 3), nn.Conv2d(cmid, cout, 1))

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # small output layers keep the first predictions near zero (stable start)
        for head in (self.heat_head, self.size_head, self.offset_head):
            nn.init.normal_(head[-1].weight, std=0.01)
        # "almost no objects": sigmoid(-2.19) ~= 0.1 -> stable focal loss
        nn.init.constant_(self.heat_head[-1].bias, -2.19)

    def forward(self, x):
        feat = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return {
            "heat": self.heat_head(feat),  # (B, C, H/8, W/8) logits
            "size": self.size_head(feat),  # (B, 2, H/8, W/8) in output cells
            "offset": self.offset_head(feat),  # (B, 2, H/8, W/8) in [0, 1) cells
        }


# --------------------------------------------------------------------------
# Target encoding, loss, decoding
# --------------------------------------------------------------------------
def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, sx: float, sy: float):
    """Max-blend an elliptical Gaussian (peak 1.0 at the centre cell)."""
    height, width = heatmap.shape
    rx, ry = int(3 * sx), int(3 * sy)
    x0, x1 = max(0, cx - rx), min(width, cx + rx + 1)
    y0, y1 = max(0, cy - ry), min(height, cy + ry + 1)
    xs = np.arange(x0, x1) - cx
    ys = np.arange(y0, y1) - cy
    g = np.exp(-(xs[None, :] ** 2 / (2 * sx**2) + ys[:, None] ** 2 / (2 * sy**2)))
    heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], g)


def encode_targets(boxes_list, labels_list, num_classes, size, stride, max_objs=128):
    """Turn per-image xyxy boxes (input pixels) into CenterNet training targets."""
    out = size // stride
    batch = len(boxes_list)
    heat = np.zeros((batch, num_classes, out, out), dtype=np.float32)
    ind = np.zeros((batch, max_objs), dtype=np.int64)
    mask = np.zeros((batch, max_objs), dtype=np.float32)
    wh = np.zeros((batch, max_objs, 2), dtype=np.float32)
    off = np.zeros((batch, max_objs, 2), dtype=np.float32)
    for b, (boxes, labels) in enumerate(zip(boxes_list, labels_list)):
        for k, (box, lab) in enumerate(zip(boxes.tolist(), labels.tolist())):
            if k >= max_objs:
                break
            cx, cy = (box[0] + box[2]) / 2 / stride, (box[1] + box[3]) / 2 / stride
            w, h = (box[2] - box[0]) / stride, (box[3] - box[1]) / stride
            ix, iy = min(out - 1, int(cx)), min(out - 1, int(cy))
            draw_gaussian(heat[b, lab], ix, iy, max(w / 6, 0.5), max(h / 6, 0.5))
            ind[b, k], mask[b, k] = iy * out + ix, 1.0
            wh[b, k], off[b, k] = (w, h), (cx - ix, cy - iy)
    return {
        "heat": torch.from_numpy(heat),
        "ind": torch.from_numpy(ind),
        "mask": torch.from_numpy(mask),
        "wh": torch.from_numpy(wh),
        "off": torch.from_numpy(off),
    }


def gather_at(pred: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) predictions -> (B, K, C) values at flat indices (B, K)."""
    batch, chans = pred.shape[:2]
    flat = pred.reshape(batch, chans, -1).permute(0, 2, 1)  # (B, HW, C)
    return flat.gather(1, ind.unsqueeze(2).expand(-1, -1, chans))


class CenterNetLoss(nn.Module):
    """Penalty-reduced focal loss (heatmap) + masked L1 (size, offset)."""

    def __init__(self, size_weight: float = 0.1, offset_weight: float = 1.0):
        super().__init__()
        self.size_weight, self.offset_weight = size_weight, offset_weight

    @staticmethod
    def focal(logits: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
        pos = gt.eq(1).float()
        neg_weight = torch.pow(1 - gt, 4)
        pos_loss = F.logsigmoid(logits) * torch.pow(1 - p, 2) * pos
        neg_loss = F.logsigmoid(-logits) * torch.pow(p, 2) * neg_weight * (1 - pos)
        num_pos = pos.sum().clamp(min=1.0)
        return -(pos_loss.sum() + neg_loss.sum()) / num_pos

    @staticmethod
    def masked_l1(pred, target, mask):
        m = mask.unsqueeze(2)
        return (torch.abs(pred - target) * m).sum() / (m.sum() * pred.shape[2] + 1e-4)

    def forward(self, out: dict, tgt: dict) -> dict:
        heat = self.focal(out["heat"], tgt["heat"])
        size = self.masked_l1(
            gather_at(out["size"], tgt["ind"]), tgt["wh"], tgt["mask"]
        )
        off = self.masked_l1(
            gather_at(out["offset"], tgt["ind"]), tgt["off"], tgt["mask"]
        )
        total = heat + self.size_weight * size + self.offset_weight * off
        return {"total": total, "heat": heat, "size": size, "offset": off}


@torch.no_grad()
def decode(out: dict, stride: int, image_size: int, topk: int = 50):
    """Heatmap peaks -> (boxes xyxy, scores, labels), each (B, K, ...)."""
    heat = torch.sigmoid(out["heat"])
    peaks = (F.max_pool2d(heat, 3, 1, 1) == heat).float()  # 3x3 "NMS"
    heat = heat * peaks
    batch, classes, height, width = heat.shape
    scores, idx = heat.reshape(batch, -1).topk(topk)
    labels = idx // (height * width)
    pix = idx % (height * width)
    ys, xs = (pix // width).float(), (pix % width).float()
    wh = gather_at(out["size"], pix)
    off = gather_at(out["offset"], pix)
    cx, cy = (xs + off[..., 0]) * stride, (ys + off[..., 1]) * stride
    bw, bh = wh[..., 0].clamp(min=0) * stride, wh[..., 1].clamp(min=0) * stride
    boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=2)
    return boxes.clamp(0, image_size), scores, labels


# --------------------------------------------------------------------------
# Metric: AP@IoU0.5 (all-point interpolation), computed from scratch
# --------------------------------------------------------------------------
def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    ix = np.clip(
        np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None
    )
    iy = np.clip(
        np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None
    )
    inter = ix * iy
    area_a = (box[2] - box[0]) * (box[3] - box[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def average_precision(dets, gts, iou_thr: float = 0.5):
    """dets: per-image (boxes, scores) for ONE class; gts: per-image boxes."""
    n_gt = sum(len(g) for g in gts)
    if n_gt == 0:
        return None
    flat = [
        (s, i, b)
        for i, (boxes, scores) in enumerate(dets)
        for b, s in zip(boxes, scores)
    ]
    flat.sort(key=lambda t: -t[0])
    used = [np.zeros(len(g), dtype=bool) for g in gts]
    tp = np.zeros(len(flat))
    for n, (_, img, box) in enumerate(flat):
        if len(gts[img]) == 0:
            continue
        ious = iou_one_to_many(box, gts[img])
        best = int(ious.argmax())
        if ious[best] >= iou_thr and not used[img][best]:
            used[img][best], tp[n] = True, 1
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]  # monotone envelope
    steps = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def mean_ap(pred_items, gt_items, num_classes, iou_thr=0.5):
    """pred_items: per image (boxes, scores, labels); gt_items: (boxes, labels)."""
    per_class = {}
    for c in range(num_classes):
        dets = [(b[l == c], s[l == c]) for b, s, l in pred_items]
        gts = [b[l == c] for b, l in gt_items]
        per_class[c] = average_precision(dets, gts, iou_thr)
    valid = [v for v in per_class.values() if v is not None]
    return (float(np.mean(valid)) if valid else 0.0), per_class


# --------------------------------------------------------------------------
# Training utilities
# --------------------------------------------------------------------------
class EarlyStopping:
    """Stop when the monitored value has not improved for ``patience`` epochs."""

    def __init__(self, patience: int = 12, min_delta: float = 1e-3):
        self.patience, self.min_delta = patience, min_delta
        self.best = float("inf")
        self.best_epoch = -1
        self.bad_epochs = 0

    def step(self, value: float, epoch: int) -> bool:
        """Return True if ``value`` is a new best."""
        if value < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = value, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_device(tgt: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in tgt.items()}


def build_scheduler(optimizer, epochs: int, warmup: int, base_lr: float):
    """Linear warm-up, then cosine decay to 1% of the base LR."""
    warmup = min(warmup, max(0, epochs - 1))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - warmup), eta_min=base_lr * 0.01
    )
    if warmup == 0:
        return cosine
    warm = torch.optim.lr_scheduler.LinearLR(optimizer, 0.1, 1.0, total_iters=warmup)
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [warm, cosine], milestones=[warmup]
    )


def train_one_epoch(model, loader, criterion, optimizer, device, cfg) -> dict:
    model.train()
    sums, count = {"total": 0.0, "heat": 0.0, "size": 0.0, "offset": 0.0}, 0
    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        tgt = to_device(
            encode_targets(
                batch["boxes"],
                batch["labels"],
                cfg["num_classes"],
                cfg["size"],
                ArmDetectorNet.STRIDE,
            ),
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        losses = criterion(model(images), tgt)
        if not torch.isfinite(losses["total"]):
            raise RuntimeError("loss became NaN/Inf - lower --lr")
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        n = images.shape[0]
        count += n
        for k in sums:
            sums[k] += losses[k].item() * n
    return {k: v / count for k, v in sums.items()}


@torch.no_grad()
def evaluate(model, loader, criterion, device, cfg):
    model.eval()
    sums, count = {"total": 0.0, "heat": 0.0, "size": 0.0, "offset": 0.0}, 0
    preds, gts = [], []
    for batch in loader:
        images = batch["images"].to(device)
        tgt = to_device(
            encode_targets(
                batch["boxes"],
                batch["labels"],
                cfg["num_classes"],
                cfg["size"],
                ArmDetectorNet.STRIDE,
            ),
            device,
        )
        out = model(images)
        losses = criterion(out, tgt)
        n = images.shape[0]
        count += n
        for k in sums:
            sums[k] += losses[k].item() * n
        boxes, scores, labels = decode(out, ArmDetectorNet.STRIDE, cfg["size"])
        for i in range(n):
            keep = scores[i] > 0.05
            preds.append(
                (
                    boxes[i][keep].cpu().numpy(),
                    scores[i][keep].cpu().numpy(),
                    labels[i][keep].cpu().numpy(),
                )
            )
            gts.append((batch["boxes"][i].numpy(), batch["labels"][i].numpy()))
    m_ap, per_class = mean_ap(preds, gts, cfg["num_classes"])
    return {k: v / count for k, v in sums.items()}, m_ap, per_class


@torch.no_grad()
def log_sample_images(writer, model, train_ds, val_ds, device, epoch, cfg, n=8):
    """Augmented training samples (with GT) and val predictions -> TensorBoard."""
    names = train_ds.class_names
    train_ds.set_epoch(epoch)  # shows this epoch's augmentations
    tiles = []
    for i in range(min(n, len(train_ds))):
        s = train_ds[i]
        tiles.append(
            draw_boxes(denormalize_image(s["image"]), s["boxes"], s["labels"], names)
        )
    grid = make_grid(torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2), nrow=4)
    writer.add_image("train/augmented_samples_with_gt", grid, epoch)

    model.eval()
    tiles = []
    for i in range(min(n, len(val_ds))):
        s = val_ds[i]
        out = model(s["image"].unsqueeze(0).to(device))
        boxes, scores, labels = decode(out, ArmDetectorNet.STRIDE, cfg["size"], topk=20)
        keep = scores[0] > 0.3
        tiles.append(
            draw_boxes(
                denormalize_image(s["image"]),
                boxes[0][keep].cpu().numpy(),
                labels[0][keep].cpu().numpy(),
                names,
                scores[0][keep].cpu().numpy(),
            )
        )
    grid = make_grid(torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2), nrow=4)
    writer.add_image("val/predictions", grid, epoch)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coco", type=Path, default=Path("data/annotations.json"))
    p.add_argument("--images", type=Path, default=Path("data/images"))
    p.add_argument("--out", type=Path, default=Path("runs/exp1"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--size", type=int, default=256, help="square input size")
    p.add_argument("--width", type=int, default=32, help="base channel width")
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    args.out.mkdir(parents=True, exist_ok=True)

    parsed = parse_coco(args.coco)
    class_names = parsed["class_names"]
    num_classes = len(class_names)
    train_idx, val_idx = split_indices(
        len(parsed["records"]), args.val_fraction, args.seed
    )
    common = dict(
        annotation_file=args.coco,
        image_dir=args.images,
        image_size=args.size,
        seed=args.seed,
    )
    train_ds = CocoDetectionDataset(train=True, indices=train_idx, **common)
    val_ds = CocoDetectionDataset(train=False, indices=val_idx, **common)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        args.batch_size,
        shuffle=True,
        generator=gen,
        num_workers=args.workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_fn,
    )

    model = ArmDetectorNet(num_classes, args.width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = CenterNetLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs, args.lr)
    stopper = EarlyStopping(args.patience)
    writer = SummaryWriter(str(args.out / "tensorboard"))
    cfg = {"num_classes": num_classes, "size": args.size}
    print(
        f"device={device} train={len(train_ds)} val={len(val_ds)} "
        f"classes={class_names} params={n_params:,}"
    )

    log_path = args.out / "metrics.jsonl"
    log_path.write_text("")
    best_map, stopped_early = 0.0, False
    for epoch in range(args.epochs):
        start = time.time()
        train_ds.set_epoch(epoch)
        train_m = train_one_epoch(
            model, train_loader, criterion, optimizer, device, cfg
        )
        val_m, m_ap, per_class = evaluate(model, val_loader, criterion, device, cfg)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_m["total"],
            "train_heatmap_loss": train_m["heat"],
            "train_size_loss": train_m["size"],
            "train_offset_loss": train_m["offset"],
            "val_loss": val_m["total"],
            "val_heatmap_loss": val_m["heat"],
            "val_size_loss": val_m["size"],
            "val_offset_loss": val_m["offset"],
            "val_map50": m_ap,
            **{f"val_ap50_{class_names[c]}": v for c, v in per_class.items()},
            "epoch_seconds": round(time.time() - start, 2),
        }
        with log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        writer.add_scalars(
            "loss", {"train": train_m["total"], "val": val_m["total"]}, epoch
        )
        writer.add_scalar("val/map50", m_ap, epoch)
        writer.add_scalar("lr", lr, epoch)
        log_sample_images(writer, model, train_ds, val_ds, device, epoch, cfg)

        improved = stopper.step(val_m["total"], epoch)
        if improved:
            best_map = m_ap
            torch.save(
                {
                    "model": model.state_dict(),
                    "class_names": class_names,
                    "args": vars(args) | {"out": str(args.out)},
                    "epoch": epoch,
                },
                args.out / "best.pt",
            )
        print(
            f"epoch {epoch:3d} | train {train_m['total']:.4f} "
            f"| val {val_m['total']:.4f} "
            f"| mAP50 {m_ap:.3f} | lr {lr:.2e}{' *' if improved else ''}"
        )
        if stopper.should_stop:
            stopped_early = True
            print(f"early stopping: no val-loss improvement for {args.patience} epochs")
            break

    writer.close()
    summary = {
        "epochs_run": epoch + 1,
        "stopped_early": stopped_early,
        "best_epoch": stopper.best_epoch,
        "best_val_loss": stopper.best,
        "map50_at_best_epoch": best_map,
        "num_parameters": n_params,
        "device": str(device),
        "seed": args.seed,
        "class_names": class_names,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

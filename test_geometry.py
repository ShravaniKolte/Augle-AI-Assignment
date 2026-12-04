"""Geometry tests: boxes/polygons must follow the image under every transform."""

import numpy as np
import cv2
import pytest

import dataset as ds


def _rect_image(w, h, box):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = 255
    return img


def _tight_box(canvas):
    """Tight xyxy box of bright pixels, in continuous coordinates."""
    mask = canvas.max(axis=2) > 160
    ys, xs = np.where(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def _run(image, box, train, seed=0, cfg=None):
    cfg = cfg or ds.AugConfig(color_jitter=False)
    rng = np.random.default_rng(seed)
    return ds.preprocess_sample(
        image, np.array([box], float), [[]], 256, train, cfg, rng
    )


def test_letterbox_box_tracks_pixels():
    box = (100, 80, 300, 200)  # on a 640x400 image (non-square -> padding)
    out = _run(_rect_image(640, 400, box), box, train=False)
    assert out["keep"].all()
    assert _iou(out["boxes"][0], _tight_box(out["image"])) > 0.95


@pytest.mark.parametrize("seed", range(25))
def test_random_affine_box_tracks_pixels(seed):
    # rectangle large and central so it stays fully inside after augmentation
    box = (220, 150, 420, 330)
    cfg = ds.AugConfig(
        color_jitter=False, max_translate=0.03, zoom_range=(0.8, 1.1), min_visible=0.9
    )
    out = _run(_rect_image(640, 480, box), box, True, seed, cfg)
    assert out["keep"].all()
    # the transformed corner-bound equals the pixel bound of the warped rect
    assert _iou(out["boxes"][0], _tight_box(out["image"])) > 0.93


def test_hflip_exact():
    m = ds.hflip_matrix(256)
    b, keep = ds.transform_boxes(np.array([[10, 20, 60, 90.0]]), m, 256, 0.0, 0.0)
    assert keep.all()
    assert np.allclose(b[0], [196, 20, 246, 90])


def test_cv_matrix_half_pixel_convention():
    # scale by 2 about the origin: continuous 1.0 -> 2.0, but pixel index 0
    # (centre 0.5) -> centre 1.0 -> index 0.5
    m = ds.to_cv_matrix(ds.scaling(2, 2))
    assert np.allclose(m, [[2, 0, 0.5], [0, 2, 0.5]])


def test_boxes_mostly_outside_are_dropped_and_clipped():
    m = ds.translation(200, 0)
    boxes = np.array([[10, 10, 50, 50], [30, 10, 70, 50]], float)
    out, keep = ds.transform_boxes(boxes, m, 256, min_visible=0.5)
    # first box -> x in [210,250] fully inside; second -> [230,270] 50% inside
    assert keep.tolist() == [True, True]
    assert out[1][2] == 256  # clipped to canvas
    out, keep = ds.transform_boxes(boxes, ds.translation(240, 0), 256, 0.5)
    assert keep.tolist() == [False, False]


@pytest.mark.parametrize("seed", range(10))
def test_polygon_mask_matches_warped_mask(seed):
    """Warping a raster mask == rasterising the transformed polygon."""
    poly = np.array([[220, 150], [420, 170], [400, 330], [230, 310]], float)
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
    img = np.stack([mask * 255] * 3, axis=2)
    cfg = ds.AugConfig(
        color_jitter=False, max_translate=0.03, zoom_range=(0.8, 1.1), min_visible=0.9
    )
    out = ds.preprocess_sample(
        img,
        np.array([[220, 150, 420, 330.0]]),
        [[poly]],
        256,
        True,
        cfg,
        np.random.default_rng(seed),
    )
    warped_mask = (out["image"].max(axis=2) > 127).astype(np.uint8)
    poly_t = np.round(out["polygons"][0][0]).astype(np.int32)
    raster = np.zeros((256, 256), np.uint8)
    cv2.fillPoly(raster, [poly_t], 1)
    inter = (warped_mask & raster).sum()
    union = (warped_mask | raster).sum()
    assert inter / union > 0.93


def test_normalize_roundtrip():
    img = np.random.default_rng(0).integers(0, 255, (32, 32, 3)).astype(np.uint8)
    back = ds.denormalize_image(ds.normalize_image(img))
    assert np.abs(back.astype(int) - img.astype(int)).max() <= 1

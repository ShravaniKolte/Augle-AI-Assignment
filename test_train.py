import numpy as np
import torch

import train as tr


def _logit(p):
    p = p.clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p))


def test_encode_decode_roundtrip():
    box = np.array([[40.0, 64.0, 136.0, 120.0]])
    tgt = tr.encode_targets([torch.tensor(box)], [torch.tensor([1])], 2, 256, 8)
    assert tgt["heat"].max() == 1.0 and tgt["heat"].shape == (1, 2, 32, 32)
    out = {
        "heat": _logit(tgt["heat"]),
        "size": torch.zeros(1, 2, 32, 32),
        "offset": torch.zeros(1, 2, 32, 32),
    }
    ind = int(tgt["ind"][0, 0])
    out["size"].view(1, 2, -1)[0, :, ind] = tgt["wh"][0, 0]
    out["offset"].view(1, 2, -1)[0, :, ind] = tgt["off"][0, 0]
    boxes, scores, labels = tr.decode(out, 8, 256, topk=3)
    assert int(labels[0, 0]) == 1 and scores[0, 0] > 0.99
    assert torch.allclose(
        boxes[0, 0], torch.tensor(box[0], dtype=torch.float32), atol=1e-3
    )


def test_focal_loss_prefers_correct_prediction():
    gt = torch.zeros(1, 1, 8, 8)
    gt[0, 0, 4, 4] = 1.0
    good = torch.full((1, 1, 8, 8), -9.0)
    good[0, 0, 4, 4] = 9.0
    bad = -good
    assert tr.CenterNetLoss.focal(good, gt) < 0.01 < tr.CenterNetLoss.focal(bad, gt)


def test_average_precision_known_values():
    gts = [np.array([[0, 0, 10, 10.0]]), np.array([[0, 0, 10, 10.0]])]
    perfect = [(np.array([[0, 0, 10, 10.0]]), np.array([0.9])) for _ in gts]
    assert tr.average_precision(perfect, gts) == 1.0
    # one hit, one miss ranked first -> precision at recall 0.5 is 0.5
    half = [
        (np.array([[50, 50, 60, 60.0]]), np.array([0.9])),
        (np.array([[0, 0, 10, 10.0]]), np.array([0.8])),
    ]
    assert abs(tr.average_precision(half, gts) - 0.25) < 1e-9
    assert (
        tr.average_precision([(np.zeros((0, 4)), np.zeros(0))], [np.zeros((0, 4))])
        is None
    )


def test_early_stopping_logic():
    es = tr.EarlyStopping(patience=2, min_delta=0.01)
    assert es.step(1.0, 0) and es.step(0.5, 1)
    assert not es.step(0.499, 2) and not es.should_stop  # not a real improvement
    assert not es.step(0.6, 3) and es.should_stop
    assert es.best_epoch == 1


def test_one_step_updates_every_parameter_and_reduces_loss():
    torch.manual_seed(0)
    model = tr.ArmDetectorNet(2, width=8)
    crit = tr.CenterNetLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randn(2, 3, 64, 64)
    boxes = [torch.tensor([[8.0, 8, 40, 40]]), torch.tensor([[20.0, 16, 60, 50]])]
    labels = [torch.tensor([0]), torch.tensor([1])]
    tgt = tr.encode_targets(boxes, labels, 2, 64, 8)
    first = None
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x), tgt)["total"]
        loss.backward()
        first = first if first is not None else loss.item()
        opt.step()
    assert loss.item() < first
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )


def test_scheduler_warmup_then_cosine():
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    sched = tr.build_scheduler(opt, epochs=10, warmup=2, base_lr=1.0)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        sched.step()
    assert lrs[0] < lrs[2] and lrs[-1] < lrs[3]

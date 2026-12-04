from types import SimpleNamespace

import llm_auditor as la


def _coco():
    def ann(i, img, cat, bbox, score):
        return {
            "id": i,
            "image_id": img,
            "category_id": cat,
            "bbox": bbox,
            "area": bbox[2] * bbox[3],
            "iscrowd": 0,
            "segmentation": [],
            "score": score,
        }

    return {
        "images": [
            {"id": 1, "file_name": "img_a.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "img_b.jpg", "width": 200, "height": 100},
        ],
        "categories": [{"id": 1, "name": "robotic arm"}, {"id": 2, "name": "gripper"}],
        "annotations": [
            ann(1, 1, 1, [10, 10, 50, 50], 0.9),
            ann(2, 1, 1, [0, 0, 40, 40], 0.8),
            ann(3, 2, 1, [20, 20, 100, 60], 0.7),
            ann(4, 2, 2, [5, 5, 2, 2], 0.2),  # tiny + low confidence
        ],
    }


METRICS = [
    {"epoch": 0, "train_loss": 3.0, "val_loss": 2.8, "val_map50": 0.1, "lr": 1e-3},
    {"epoch": 1, "train_loss": 2.0, "val_loss": 1.5, "val_map50": 0.5, "lr": 1e-3},
    {"epoch": 2, "train_loss": 1.0, "val_loss": 1.9, "val_map50": 0.4, "lr": 5e-4},
]


def test_class_distribution_exact():
    out = la.AuditTools(_coco()).class_distribution()
    assert out["per_class"]["robotic arm"]["count"] == 3
    assert out["per_class"]["gripper"]["share_percent"] == 25.0
    assert out["imbalance_ratio_majority_to_minority"] == 3.0
    assert out["minority_class"] == "gripper"


def test_find_small_boxes_flags_only_tiny_box():
    out = la.AuditTools(_coco()).find_small_boxes()
    assert out["n_flagged"] == 1 and out["smallest"][0]["annotation_id"] == 4
    assert out["smallest"][0]["area_px"] == 4.0
    assert (
        la.AuditTools(_coco()).find_small_boxes(max_relative_area=0.5)["n_flagged"] >= 3
    )


def test_area_stats_and_low_confidence_and_training_summary():
    tools = la.AuditTools(_coco(), METRICS)
    assert tools.box_area_stats("gripper")["n_boxes"] == 1
    low = tools.find_low_confidence_boxes(max_score=0.5)
    assert low["n_flagged"] == 1 and low["lowest"][0]["annotation_id"] == 4
    ts = tools.training_summary()
    assert ts["best_val_loss_epoch"] == 1 and ts["best_val_map50_epoch"] == 1
    assert ts["val_loss_change_after_best"] == 0.4  # 1.9 - 1.5 -> overfitting sign


def test_dispatch_errors_are_returned_not_raised():
    tools = la.AuditTools(_coco())
    assert "error" in tools.dispatch("delete_everything", {})
    assert "error" in tools.dispatch("box_area_stats", {"category": "tank"})
    assert "error" in tools.dispatch("find_small_boxes", {"bogus": 1})


def test_chunking_and_retrieval():
    chunks = la.build_annotation_chunks(_coco()) + la.build_metric_chunks(METRICS)
    ids = [c.chunk_id for c in chunks]
    assert "dataset_overview" in ids and "training_overview" in ids
    store = la.VectorStore(la.TfidfEmbedder())
    store.add(chunks)
    hits = store.search("how many gripper annotations and what share", k=3)
    assert hits[0][0].chunk_id == "category_gripper"
    assert [s for _, s in hits] == sorted([s for _, s in hits], reverse=True)
    hits = store.search("training epochs validation loss", k=2)
    assert all(c.source == "metrics" for c, _ in hits)


class FakeClient:
    """Scripted stand-in for anthropic.Anthropic: tool_use first, then text."""

    def __init__(self):
        self.calls = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            block = SimpleNamespace(
                type="tool_use", id="tu_1", name="find_small_boxes", input={"limit": 3}
            )
            return SimpleNamespace(stop_reason="tool_use", content=[block])
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text="1 tiny box.")],
        )


def test_tool_calling_loop_executes_tool_and_returns_result_to_model():
    coco = _coco()
    store = la.VectorStore(la.TfidfEmbedder())
    store.add(la.build_annotation_chunks(coco))
    client = FakeClient()
    result = la.DataAuditor(client, store, la.AuditTools(coco)).ask("any small boxes?")
    assert result["answer"] == "1 tiny box."
    assert [c["tool"] for c in result["tool_calls"]] == ["find_small_boxes"]
    assert result["tool_calls"][0]["output"]["n_flagged"] == 1
    messages = client.calls[1]["messages"]  # same list object, grows each round
    assert messages[2]["role"] == "user"
    assert messages[2]["content"][0]["tool_use_id"] == "tu_1"
    assert '"n_flagged": 1' in messages[2]["content"][0]["content"]
    assert "<context>" in client.calls[0]["messages"][0]["content"]
    assert client.calls[0]["tools"] == la.TOOL_SCHEMAS


def test_loop_is_bounded():
    coco = _coco()
    store = la.VectorStore(la.TfidfEmbedder())
    store.add(la.build_annotation_chunks(coco))

    class Looping(FakeClient):
        def _create(self, **kwargs):
            self.calls.append(kwargs)
            block = SimpleNamespace(
                type="tool_use", id="x", name="class_distribution", input={}
            )
            return SimpleNamespace(stop_reason="tool_use", content=[block])

    client = Looping()
    la.DataAuditor(client, store, la.AuditTools(coco), max_rounds=3).ask("q")
    assert len(client.calls) == 3

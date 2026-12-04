"""Phase 3: agentic RAG data auditor over COCO annotations + training metrics.

Pipeline
  1. Ingest   : COCO JSON + metrics.jsonl (from train.py) -> text chunks.
  2. Embed    : chunks -> vectors (sentence-transformers, or TF-IDF offline).
  3. Retrieve : question -> top-k chunks by cosine similarity (grounding).
  4. Tools    : the LLM may call Python tools that compute exact statistics
                over the WHOLE annotation file (retrieval only sees a sample).

    export ANTHROPIC_API_KEY=...
    python llm_auditor.py --coco data/annotations.json \
        --metrics runs/exp1/metrics.jsonl --demo
    python llm_auditor.py ... --query "Is the dataset balanced?"
    python llm_auditor.py ... --demo --no-llm     # retrieval + tools, no API key
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_MODEL = os.environ.get("AUDITOR_MODEL", "claude-sonnet-5-5")
IMAGES_PER_CHUNK = 5
EPOCHS_PER_CHUNK = 5

DEMO_QUERIES = [
    "Is the dataset class-balanced? Quantify the imbalance.",
    "Are there suspiciously small bounding boxes? List the worst offenders.",
    "Which auto-generated labels look the least trustworthy?",
    "Summarise the training run: did the model overfit, and when did "
    "validation loss bottom out?",
]


# --------------------------------------------------------------------------
# 1. Ingestion: structured JSON -> text chunks
# --------------------------------------------------------------------------
@dataclass
class Chunk:
    chunk_id: str
    source: str  # "annotations" or "metrics"
    text: str


def load_metrics(path: str | Path | None) -> list[dict]:
    if path is None or not Path(path).is_file():
        return []
    lines = Path(path).read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _percentiles(values, ndigits: int = 2) -> dict:
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return {}
    p = np.percentile(v, [5, 25, 50, 75, 95])
    return {
        "min": round(float(v.min()), ndigits),
        "p5": round(float(p[0]), ndigits),
        "p25": round(float(p[1]), ndigits),
        "median": round(float(p[2]), ndigits),
        "p75": round(float(p[3]), ndigits),
        "p95": round(float(p[4]), ndigits),
        "max": round(float(v.max()), ndigits),
        "mean": round(float(v.mean()), ndigits),
    }


def _summary_chunks(coco, cats, images, counts, total) -> list[Chunk]:
    """Dataset-health chunks phrased the way a user would ask about them."""
    share = ", ".join(f"{n}: {c} ({100 * c / total:.1f}%)" for n, c in counts.items())
    biggest, smallest = max(counts.values()), min(counts.values())
    ratio = f"{biggest / smallest:.2f}" if smallest else "undefined"
    chunks = [
        Chunk(
            "class_balance",
            "annotations",
            f"Class balance and class imbalance of the dataset: {share}. "
            f"Majority-to-minority ratio {ratio}.",
        )
    ]
    ranked = sorted(coco["annotations"], key=lambda a: a["area"])[:5]
    if ranked:
        rows = "; ".join(
            f"{images[a['image_id']]['file_name']} {cats[a['category_id']]} "
            f"area={a['area']:.0f}px^2"
            for a in ranked
        )
        chunks.append(
            Chunk(
                "smallest_boxes",
                "annotations",
                "Small, tiny or suspicious bounding boxes: the five smallest "
                f"boxes by area are {rows}.",
            )
        )
    scored = sorted(
        (a for a in coco["annotations"] if "score" in a), key=lambda a: a["score"]
    )
    if scored:
        rows = "; ".join(
            f"{images[a['image_id']]['file_name']} {cats[a['category_id']]} "
            f"score={a['score']}"
            for a in scored[:5]
        )
        chunks.append(
            Chunk(
                "lowest_confidence_labels",
                "annotations",
                "Label quality and trustworthiness of the auto-generated labels "
                "(detector confidence scores): "
                f"{_percentiles([a['score'] for a in scored])}. Lowest-confidence "
                f"labels: {rows}.",
            )
        )
    return chunks


def build_annotation_chunks(coco: dict) -> list[Chunk]:
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}
    by_image: dict[int, list] = {i: [] for i in images}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    counts = {name: 0 for name in cats.values()}
    areas = {name: [] for name in cats.values()}
    for ann in coco["annotations"]:
        counts[cats[ann["category_id"]]] += 1
        areas[cats[ann["category_id"]]].append(ann["area"])
    per_image = [len(v) for v in by_image.values()]
    widths = [im["width"] for im in images.values()]
    heights = [im["height"] for im in images.values()]

    chunks = [
        Chunk(
            "dataset_overview",
            "annotations",
            f"Dataset overview: {len(images)} images, "
            f"{len(coco['annotations'])} annotations, {len(cats)} categories "
            f"({', '.join(cats.values())}). Annotations per image: "
            f"{_percentiles(per_image)}. Image widths: {_percentiles(widths)}; "
            f"heights: {_percentiles(heights)}.",
        )
    ]
    total = max(1, len(coco["annotations"]))
    for name in cats.values():
        chunks.append(
            Chunk(
                f"category_{name.replace(' ', '_')}",
                "annotations",
                f"Category '{name}': {counts[name]} annotations "
                f"({100 * counts[name] / total:.1f}% of all). Box area in px^2 "
                f"statistics: {_percentiles(areas[name])}.",
            )
        )
    chunks += _summary_chunks(coco, cats, images, counts, total)
    ordered = sorted(images.values(), key=lambda im: im["id"])
    for start in range(0, len(ordered), IMAGES_PER_CHUNK):
        group, lines = ordered[start : start + IMAGES_PER_CHUNK], []
        for im in group:
            anns = by_image.get(im["id"], [])
            desc = "; ".join(
                f"{cats[a['category_id']]} bbox(xywh)="
                f"{[round(v, 1) for v in a['bbox']]} area={a['area']:.0f}"
                + (f" score={a['score']}" if "score" in a else "")
                for a in anns
            )
            lines.append(
                f"Image id={im['id']} file={im['file_name']} "
                f"size={im['width']}x{im['height']} n_annotations={len(anns)}: "
                f"{desc or 'none'}"
            )
        chunks.append(
            Chunk(
                f"images_{group[0]['id']}_to_{group[-1]['id']}",
                "annotations",
                "Per-image bounding box annotations:\n" + "\n".join(lines),
            )
        )
    return chunks


def build_metric_chunks(rows: list[dict]) -> list[Chunk]:
    if not rows:
        return []
    best = min(rows, key=lambda r: r["val_loss"])
    chunks = [
        Chunk(
            "training_overview",
            "metrics",
            f"Training log: {len(rows)} epochs. Best validation loss "
            f"{best['val_loss']:.4f} at epoch {best['epoch']} (val mAP50 "
            f"{best['val_map50']:.3f}). Final epoch {rows[-1]['epoch']}: train "
            f"loss {rows[-1]['train_loss']:.4f}, val loss "
            f"{rows[-1]['val_loss']:.4f}, val mAP50 {rows[-1]['val_map50']:.3f}, "
            f"learning rate {rows[-1]['lr']:.2e}.",
        )
    ]
    for start in range(0, len(rows), EPOCHS_PER_CHUNK):
        group = rows[start : start + EPOCHS_PER_CHUNK]
        header = (
            f"Training log, epochs {group[0]['epoch']}-{group[-1]['epoch']} "
            "(train loss, validation loss, validation mAP50, learning rate):\n"
        )
        text = header + "\n".join(
            f"epoch {r['epoch']}: train_loss={r['train_loss']:.4f} "
            f"val_loss={r['val_loss']:.4f} val_map50={r['val_map50']:.3f} "
            f"lr={r['lr']:.2e}"
            for r in group
        )
        chunks.append(
            Chunk(
                f"epochs_{group[0]['epoch']}_to_{group[-1]['epoch']}", "metrics", text
            )
        )
    return chunks


# --------------------------------------------------------------------------
# 2. Embeddings + vector store
# --------------------------------------------------------------------------
class TfidfEmbedder:
    """Offline fallback: TF-IDF vectors (fit on the chunks themselves)."""

    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), sublinear_tf=True
        )
        self.fitted = False

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            self.fitted = True
            return self.vectorizer.fit_transform(texts).toarray()
        return self.vectorizer.transform(texts).toarray()


class SentenceTransformerEmbedder:
    """Semantic embeddings from a small local model (downloads ~90 MB once)."""

    name = "minilm"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def make_embedder(kind: str):
    if kind == "tfidf":
        return TfidfEmbedder()
    try:
        return SentenceTransformerEmbedder()
    except Exception as exc:  # no network / package missing
        print(f"[warn] MiniLM unavailable ({exc}); falling back to TF-IDF")
        return TfidfEmbedder()


class VectorStore:
    """Tiny in-memory vector store; cosine similarity on L2-normalised rows."""

    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)

    @staticmethod
    def _normalise(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return (x / np.maximum(norms, 1e-12)).astype(np.float32)

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self.vectors = self._normalise(self.embedder.embed([c.text for c in chunks]))

    def search(self, query: str, k: int = 6) -> list[tuple[Chunk, float]]:
        q = self._normalise(self.embedder.embed([query]))[0]
        scores = self.vectors @ q
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        payload = [c.__dict__ for c in self.chunks]
        (folder / "chunks.json").write_text(json.dumps(payload, indent=1))


# --------------------------------------------------------------------------
# 3. Tools the LLM can call (exact computation over the full JSON)
# --------------------------------------------------------------------------
class AuditTools:
    """Pure-Python analysis functions; all return JSON-serialisable dicts."""

    def __init__(self, coco: dict, metrics: list[dict] | None = None) -> None:
        self.cats = {c["id"]: c["name"] for c in coco["categories"]}
        self.images = {im["id"]: im for im in coco["images"]}
        self.anns = coco["annotations"]
        self.metrics = metrics or []

    # -- helpers ----------------------------------------------------------
    def _row(self, ann: dict) -> dict:
        im = self.images[ann["image_id"]]
        rel = ann["area"] / (im["width"] * im["height"])
        row = {
            "annotation_id": ann["id"],
            "file": im["file_name"],
            "category": self.cats[ann["category_id"]],
            "bbox_xywh": [round(v, 1) for v in ann["bbox"]],
            "area_px": round(ann["area"], 1),
            "relative_area": round(rel, 6),
        }
        if "score" in ann:
            row["score"] = ann["score"]
        return row

    def _select(self, category: str | None) -> list[dict]:
        if category is None:
            return self.anns
        wanted = [i for i, n in self.cats.items() if n.lower() == category.lower()]
        if not wanted:
            raise ValueError(
                f"unknown category '{category}'; use {list(self.cats.values())}"
            )
        return [a for a in self.anns if a["category_id"] == wanted[0]]

    # -- tools ------------------------------------------------------------
    def class_distribution(self) -> dict:
        counts = {n: 0 for n in self.cats.values()}
        image_sets = {n: set() for n in self.cats.values()}
        for a in self.anns:
            name = self.cats[a["category_id"]]
            counts[name] += 1
            image_sets[name].add(a["image_id"])
        total = max(1, len(self.anns))
        smallest = min(counts, key=counts.get)
        largest = max(counts, key=counts.get)
        ratio = counts[largest] / counts[smallest] if counts[smallest] else None
        return {
            "total_annotations": len(self.anns),
            "per_class": {
                n: {
                    "count": c,
                    "share_percent": round(100 * c / total, 1),
                    "images_containing": len(image_sets[n]),
                }
                for n, c in counts.items()
            },
            "majority_class": largest,
            "minority_class": smallest,
            "imbalance_ratio_majority_to_minority": (
                None if ratio is None else round(ratio, 2)
            ),
        }

    def box_area_stats(self, category: str | None = None) -> dict:
        sel = self._select(category)
        areas = [a["area"] for a in sel]
        rel = [self._row(a)["relative_area"] for a in sel]
        return {
            "category": category or "all",
            "n_boxes": len(sel),
            "area_px": _percentiles(areas),
            "relative_area": _percentiles(rel, ndigits=6),
        }

    def find_small_boxes(
        self,
        max_relative_area: float = 0.001,
        min_side_px: float = 8.0,
        limit: int = 10,
    ) -> dict:
        """Flag boxes with tiny relative area OR a very short side."""
        hits = []
        for a in self.anns:
            row = self._row(a)
            if (
                row["relative_area"] < max_relative_area
                or min(a["bbox"][2:]) < min_side_px
            ):
                hits.append(row)
        hits.sort(key=lambda r: r["area_px"])
        return {
            "rule": (
                f"relative_area < {max_relative_area} "
                f"OR min(width, height) < {min_side_px}px"
            ),
            "n_flagged": len(hits),
            "n_total": len(self.anns),
            "percent_flagged": round(100 * len(hits) / max(1, len(self.anns)), 2),
            "smallest": hits[:limit],
        }

    def find_low_confidence_boxes(
        self, max_score: float = 0.4, limit: int = 10
    ) -> dict:
        """Auto-labels whose detector confidence is below ``max_score``."""
        scored = [a for a in self.anns if "score" in a]
        if not scored:
            return {"error": "annotations carry no 'score' field"}
        hits = sorted(
            (a for a in scored if a["score"] < max_score), key=lambda a: a["score"]
        )
        return {
            "rule": f"score < {max_score}",
            "n_flagged": len(hits),
            "n_scored": len(scored),
            "score_stats": _percentiles([a["score"] for a in scored]),
            "lowest": [self._row(a) for a in hits[:limit]],
        }

    def training_summary(self) -> dict:
        rows = self.metrics
        if not rows:
            return {"error": "no training metrics were loaded"}
        best = min(rows, key=lambda r: r["val_loss"])
        last = rows[-1]
        best_map = max(rows, key=lambda r: r["val_map50"])
        after = [r["val_loss"] for r in rows if r["epoch"] > best["epoch"]]
        return {
            "epochs_logged": len(rows),
            "best_val_loss": round(best["val_loss"], 4),
            "best_val_loss_epoch": best["epoch"],
            "best_val_map50": round(best_map["val_map50"], 4),
            "best_val_map50_epoch": best_map["epoch"],
            "final_train_loss": round(last["train_loss"], 4),
            "final_val_loss": round(last["val_loss"], 4),
            "final_gap_val_minus_train": round(
                last["val_loss"] - last["train_loss"], 4
            ),
            "val_loss_change_after_best": (
                round(after[-1] - best["val_loss"], 4) if after else 0.0
            ),
            "epochs_after_best": len(after),
        }

    def dispatch(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if name not in TOOL_NAMES or fn is None:
            return {"error": f"unknown tool '{name}'"}
        try:
            return fn(**(args or {}))
        except (TypeError, ValueError) as exc:
            return {"error": str(exc)}


TOOL_SCHEMAS = [
    {
        "name": "class_distribution",
        "description": "Count annotations per class over the whole dataset and "
        "report the majority/minority class and the imbalance ratio.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "box_area_stats",
        "description": "Area statistics (px^2 and fraction of image) of bounding "
        "boxes, optionally for one category.",
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Category name; omit for all.",
                }
            },
        },
    },
    {
        "name": "find_small_boxes",
        "description": "Find suspiciously small bounding boxes by computing areas "
        "over every annotation. Returns the count flagged and the smallest ones.",
        "input_schema": {
            "type": "object",
            "properties": {
                "max_relative_area": {
                    "type": "number",
                    "description": "Flag boxes below this fraction of the image "
                    "area (default 0.001).",
                },
                "min_side_px": {
                    "type": "number",
                    "description": "Flag boxes with a side shorter than this "
                    "(default 8).",
                },
                "limit": {
                    "type": "integer",
                    "description": "How many to list (default 10).",
                },
            },
        },
    },
    {
        "name": "find_low_confidence_boxes",
        "description": "List auto-generated labels with low detector confidence.",
        "input_schema": {
            "type": "object",
            "properties": {
                "max_score": {
                    "type": "number",
                    "description": "Score threshold (default 0.4).",
                },
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "training_summary",
        "description": "Summarise the training log: best epoch, final losses, "
        "train/val gap and validation mAP.",
        "input_schema": {"type": "object", "properties": {}},
    },
]
TOOL_NAMES = {t["name"] for t in TOOL_SCHEMAS}

SYSTEM_PROMPT = (
    "You audit an object-detection dataset (COCO annotations auto-generated by "
    "Grounding DINO) and its training log. Retrieved context chunks are given "
    "inside <context>; they are only a sample. Ground every claim in them and "
    "cite chunk ids in square brackets. For any count, percentage, area or "
    "comparison over the whole dataset, call a tool instead of estimating. "
    "Never invent numbers. Be concise and end with a one-line recommendation."
)


# --------------------------------------------------------------------------
# 4. RAG + tool-calling loop
# --------------------------------------------------------------------------
class DataAuditor:
    def __init__(
        self,
        client,
        store: VectorStore,
        tools: AuditTools,
        model: str = DEFAULT_MODEL,
        top_k: int = 6,
        max_rounds: int = 5,
    ):
        self.client, self.store, self.tools = client, store, tools
        self.model, self.top_k, self.max_rounds = model, top_k, max_rounds

    def retrieve(self, question: str) -> list[tuple[Chunk, float]]:
        return self.store.search(question, self.top_k)

    @staticmethod
    def format_context(hits) -> str:
        return "\n\n".join(f"[{c.chunk_id}] ({c.source})\n{c.text}" for c, _ in hits)

    def ask(self, question: str) -> dict:
        hits = self.retrieve(question)
        messages = [
            {
                "role": "user",
                "content": f"<context>\n{self.format_context(hits)}\n</context>\n\n"
                f"Question: {question}",
            }
        ]
        tool_calls, response = [], None
        for _ in range(self.max_rounds):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                break
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                output = self.tools.dispatch(block.name, dict(block.input))
                tool_calls.append(
                    {"tool": block.name, "input": dict(block.input), "output": output}
                )
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(output),
                        "is_error": "error" in output,
                    }
                )
            messages.append({"role": "user", "content": results})
        answer = "".join(b.text for b in response.content if b.type == "text")
        return {
            "question": question,
            "retrieved": [(c.chunk_id, round(s, 3)) for c, s in hits],
            "tool_calls": tool_calls,
            "answer": answer,
        }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_pipeline(coco_path, metrics_path, embedder_kind):
    coco = json.loads(Path(coco_path).read_text())
    rows = load_metrics(metrics_path)
    chunks = build_annotation_chunks(coco) + build_metric_chunks(rows)
    store = VectorStore(make_embedder(embedder_kind))
    store.add(chunks)
    print(f"[ingest] {len(chunks)} chunks embedded with '{store.embedder.name}'")
    return store, AuditTools(coco, rows)


def no_llm_answer(store: VectorStore, tools: AuditTools, question: str, k: int) -> dict:
    """Debug mode: show retrieval, and run the tool a keyword router would pick."""
    q = question.lower()
    routes = [
        ("small", "find_small_boxes"),
        ("balanc", "class_distribution"),
        ("imbalance", "class_distribution"),
        ("trust", "find_low_confidence_boxes"),
        ("confiden", "find_low_confidence_boxes"),
        ("train", "training_summary"),
        ("overfit", "training_summary"),
    ]
    calls = []
    for key, tool in routes:
        if key in q and tool not in [c["tool"] for c in calls]:
            calls.append(
                {"tool": tool, "input": {}, "output": tools.dispatch(tool, {})}
            )
    hits = store.search(question, k)
    return {
        "question": question,
        "retrieved": [(c.chunk_id, round(s, 3)) for c, s in hits],
        "tool_calls": calls,
        "answer": "(--no-llm: no model call was made)",
    }


def render_markdown(result: dict) -> str:
    lines = [
        f"### Q: {result['question']}",
        "",
        "**Retrieved chunks:** "
        + ", ".join(f"{i} ({s})" for i, s in result["retrieved"]),
        "",
    ]
    for call in result["tool_calls"]:
        lines += [
            f"**Tool call:** `{call['tool']}({json.dumps(call['input'])})`",
            "```json",
            json.dumps(call["output"], indent=2),
            "```",
            "",
        ]
    lines += ["**Answer:**", "", result["answer"], ""]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--coco", type=Path, default=Path("data/annotations.json"))
    p.add_argument("--metrics", type=Path, default=Path("runs/exp1/metrics.jsonl"))
    p.add_argument("--embedder", choices=["minilm", "tfidf"], default="minilm")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--query", help="ask one question")
    p.add_argument("--demo", action="store_true", help="run the demo questions")
    p.add_argument(
        "--no-llm", action="store_true", help="skip the model (no API key needed)"
    )
    p.add_argument("--out", type=Path, default=Path("outputs/auditor_demo.md"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    store, tools = build_pipeline(args.coco, args.metrics, args.embedder)
    client = None
    if not args.no_llm:
        import anthropic  # needs ANTHROPIC_API_KEY in the environment

        client = anthropic.Anthropic()
        auditor = DataAuditor(client, store, tools, args.model, args.top_k)
    questions = DEMO_QUERIES if args.demo else ([args.query] if args.query else [])
    if not questions:
        raise SystemExit("give --query '...' or --demo")
    blocks = []
    for q in questions:
        result = (
            no_llm_answer(store, tools, q, args.top_k)
            if args.no_llm
            else auditor.ask(q)
        )
        text = render_markdown(result)
        print(text)
        blocks.append(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("# Auditor demo run\n\n" + "\n".join(blocks))
    print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()

# AI Intern Assignment — Automated Curation, Vision Training & LLM Data Auditing

An end-to-end pipeline for **industrial robotic arms**:

```
Playwright scrape ─▶ Grounding DINO auto-labels ─▶ COCO JSON (validated)
        ─▶ OpenCV preprocessing + custom Dataset ─▶ custom CNN, manual training loop
        ─▶ TensorBoard + metrics.jsonl ─▶ RAG auditor (vector store + LLM tool calling)
```

| File | Phase | Purpose |
|---|---|---|
| `collect_and_annotate.py` | 1 | Scrape ≥150 images, zero-shot label, write + validate COCO JSON |
| `dataset.py` | 1/2 | COCO parser, OpenCV resize/normalise/affine pipeline, PyTorch `Dataset` |
| `train.py` | 2 | Custom CNN detector, loss, scheduler, early stopping, TensorBoard |
| `llm_auditor.py` | 3 | Chunking, embeddings, vector store, RAG, tool-calling loop |
| `tests/` | – | 60 pytest tests (geometry, dataset, loss/metric, tools, tool-calling loop) |

## Setup

Python **3.10 – 3.12** (tested on 3.12). Versions are pinned in `requirements.txt`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   |  source .venv/bin/activate  (Linux/macOS)
pip install -r requirements.txt
```

The scraper drives an installed browser (`channel="msedge"` in
`collect_and_annotate.py`; use `"chrome"` if you prefer). To use Playwright's own
Chromium instead, run `python -m playwright install chromium` and remove the
`channel=` argument.

## Run

```bash
# Phase 1 – scrape, auto-label, write data/annotations.json (schema-validated)
python collect_and_annotate.py --out data --min-images 150

# Phase 2 – train, then inspect curves and sample images
python train.py --coco data/annotations.json --images data/images --out runs/exp1
tensorboard --logdir runs/exp1/tensorboard

# Phase 3 – audit (needs ANTHROPIC_API_KEY; model via --model or AUDITOR_MODEL)
python llm_auditor.py --coco data/annotations.json \
    --metrics runs/exp1/metrics.jsonl --demo
python llm_auditor.py ... --query "Is the dataset class-balanced?"
python llm_auditor.py ... --demo --no-llm       # retrieval + tools only, no API key
python llm_auditor.py ... --embedder tfidf      # offline embeddings fallback

# Tests and lint
python -m pytest -q
flake8
```

No internet or GPU? `python -m tests.synthetic --out data_synth --n 60` creates a
small **synthetic** COCO dataset so phases 2–3 can be run end to end.

## Phase 1 — data engineering and geometry

* **Scraping:** Playwright opens Bing Images for several queries, scrolls to load
  results and reads the full-resolution URL of each result. Downloads are decoded
  with OpenCV and rejected if corrupt, shorter than 600 px on the short side, or
  an exact duplicate (MD5). More images than needed are collected because some
  URLs fail and some images get no detections.
* **Auto-labeling:** Grounding DINO (`grounding-dino-tiny`, zero-shot) with the text
  prompt `"robotic arm. gripper."`. Boxes are clipped to the image, tiny/degenerate
  boxes dropped, and per-class NMS removes duplicates.
* **COCO JSON:** `images`, `annotations` (`bbox=[x,y,w,h]`, `area`, `iscrowd`,
  `segmentation`, plus the detector `score`), `categories`. `validate_coco` checks
  unique ids, referential integrity, existing files, positive in-bounds boxes and
  `area == w*h`; the pipeline stops if anything fails, and `pycocotools` loads the
  file as an independent check.
* **Preprocessing (`dataset.py`):** letterbox resize (aspect preserved, gray pad) →
  optional flip + random affine (rotation ±10°, zoom 0.75–1.25, shear ±5°,
  translation ±10 %) → ImageNet normalisation. Brightness/contrast jitter is
  applied before the warp and moves no pixels.
* **Why boxes stay correct:** every geometric step is a 3×3 matrix in continuous
  pixel coordinates; they are multiplied into one matrix that is applied to the
  four box corners (axis-aligned bound of the result, clipped) and to polygon
  points, and converted to OpenCV's pixel-centre convention (`M_cv = T(-½) M T(+½)`)
  for a single `warpAffine`. While training, boxes that end up <30 % visible (or <1 px) are dropped.
  Tests draw a white rectangle, run the pipeline and require the transformed box
  to match the warped pixels (IoU > 0.93, 25 random augmentations), and compare a
  warped raster mask with a rasterised transformed polygon.

## Phase 2 — model, loss and training

**Detector:** a small CenterNet-style network written from scratch (no torchvision
models): each object is one peak on a class heatmap, plus box size and a sub-cell
centre offset read at that peak. 1.47 M parameters, stride 8 (256 px → 32×32 grid).

| Decision | Choice | Reason |
|---|---|---|
| Stem | 5×5 conv, stride 2 | Larger early view than 3×3 at the same stride and cheaper than 7×7 |
| Body | 3 stages × 2 residual blocks (3×3 convs), strides 2/2/1 after the stem | Enough depth for this dataset size; 13 backbone convs |
| Skip connections | Identity, or 1×1 conv + BN when shape changes | Eases gradient flow when training from scratch on little data |
| Dilation 2 in stage 3 | Last 4 convs | Receptive field grows from 89 px to 217 px (233 px at the heatmap output incl. the head conv, measured via gradients) without losing resolution |
| Normalisation | BatchNorm after every conv, conv bias off | Stable training; bias is redundant before BN |
| Heads | 3×3 conv + 1×1 conv each (heatmap, size, offset) | Small, separate heads; last layers initialised near zero, heatmap bias −2.19 |

**Loss:** penalty-reduced focal loss on the heatmap (Gaussian-smoothed targets) +
0.1 × L1 on box size + 1.0 × L1 on offset, the L1 terms only at object centres.

**Training loop (`train.py`):** manual loop — `zero_grad(set_to_none=True)`,
`backward()`, gradient clipping (10.0), AdamW step, NaN/Inf guard, explicit
`.to(device)` for images and targets, `model.train()/eval()` and `torch.no_grad()`
for validation. Scheduler: 3-epoch linear warm-up then cosine decay (`SequentialLR`).
Early stopping on validation loss (patience 12), best checkpoint saved to
`best.pt`. Metric: **AP@IoU 0.5** (all-point interpolation) implemented from scratch.

**Tracking (TensorBoard):** train/val loss, val mAP50, learning rate, and **every
epoch** two image grids: augmented training samples with ground-truth boxes and
validation predictions. `metrics.jsonl` (one JSON row per epoch) and `summary.json`
are also written; the auditor ingests `metrics.jsonl`.

## Phase 3 — agentic RAG data auditor

1. **Ingest:** the COCO file becomes text chunks (dataset overview, per-class stats,
   class-balance / smallest-box / lowest-confidence summaries, 5 images per chunk);
   `metrics.jsonl` becomes chunks of 5 epochs plus a training overview.
2. **Embed + store:** `sentence-transformers/all-MiniLM-L6-v2` (TF-IDF offline
   fallback) into a small cosine-similarity vector store.
3. **RAG:** the question is embedded, the top-k chunks are placed in the prompt and
   the model must cite chunk ids.
4. **Tool calling:** retrieval only sees a sample, so the LLM can call Python tools
   that compute exact answers over the whole JSON: `class_distribution`,
   `box_area_stats`, `find_small_boxes`, `find_low_confidence_boxes`,
   `training_summary`. The loop executes tool calls, returns results as
   `tool_result` messages and stops at the final answer (max 5 rounds). Tool errors
   are returned to the model instead of raising.

The demo asks four questions that exercise four distinct tools. Results are written
to `outputs/auditor_demo.md`.

## Reproducibility

Seeds for `random`, NumPy and PyTorch; `cudnn.deterministic=True`; seeded train/val
split; augmentation randomness depends only on `(seed, epoch, sample index)`, so
results do not depend on the number of DataLoader workers. All dependency versions
are pinned.

## Demo run

### A. End-to-end smoke test on **synthetic** data (offline, CPU)

Run inside a sandbox without internet access, so this exercises phases 2–3 only;
Playwright scraping and Grounding DINO were **not** run there. Data: 60 synthetic
images (48 train / 12 val), 119 annotations, 2 classes.

```
$ python -m tests.synthetic --out smoke_data --n 60
$ python train.py --coco smoke_data/annotations.json --images smoke_data/images \
      --out runs/exp1 --epochs 25 --batch-size 8 --patience 8
device=cpu train=48 val=12 classes=['robotic arm', 'gripper'] params=1,472,550
epoch   0 | train 3.8744 | val 3.7505 | mAP50 0.000 | lr 2.00e-04 *
epoch   2 | train 2.6314 | val 1.8495 | mAP50 0.504 | lr 1.40e-03 *
epoch   5 | train 1.2563 | val 1.3147 | mAP50 0.625 | lr 1.96e-03 *
epoch   9 | train 0.9119 | val 0.7541 | mAP50 0.921 | lr 1.66e-03 *
epoch  13 | train 0.8234 | val 0.6405 | mAP50 0.919 | lr 1.15e-03 *
epoch  19 | train 0.6637 | val 0.5275 | mAP50 0.918 | lr 3.62e-04 *
epoch  23 | train 0.6760 | val 0.4709 | mAP50 0.919 | lr 6.01e-05 *
epoch  24 | train 0.6747 | val 0.4712 | mAP50 0.919 | lr 3.01e-05
best_epoch 23, best_val_loss 0.4709, 25 epochs, ~6 s/epoch on 1 CPU core
```

(`*` = new best validation loss. Train loss is higher than val loss late in
training because it is measured with augmentation on and BatchNorm in train mode.)

Auditor, retrieval + tools only (`--demo --no-llm --embedder tfidf`):

```
Q: Is the dataset class-balanced?   retrieved: class_balance (0.41), ...
tool class_distribution({}) ->
  robotic arm 98 (82.4 %), gripper 21 (17.6 %), imbalance ratio 4.67
Q: Are there suspiciously small bounding boxes?   retrieved: smallest_boxes (0.31), ...
tool find_small_boxes({}) -> 5 of 119 flagged (4.2 %), all 3x3 px grippers
Q: Which auto-generated labels look least trustworthy?   retrieved: lowest_confidence_labels (0.30), ...
tool find_low_confidence_boxes({}) -> 5 flagged with score < 0.4 (min 0.31)
Q: Summarise the training run ...   retrieved: training_overview (0.15), epochs_5_to_9, ...
tool training_summary({}) -> best val loss 0.4709 @ epoch 23, best mAP50 0.9208 @ epoch 9
```

The tiny boxes and the class imbalance were injected on purpose, to confirm the
tools find them.

### B. Run on the scraped robotic-arm dataset

> **TODO before submitting:** paste the real logs here — the final lines of
> `collect_and_annotate.py` ("Schema valid"), the `train.py` epoch log and
> `summary.json`, a TensorBoard screenshot, and `outputs/auditor_demo.md` from an
> LLM-backed `--demo` run.

## Known limitations

* Bing's page structure changes; if scraping returns 0 URLs, the `a.iusc` selector
  in `scrape_image_urls` needs updating. Check image licensing before reusing or
  redistributing scraped images.
* Zero-shot labels are noisy (the auditor is there to surface this), and stride 8
  cannot resolve objects smaller than about 8 px.
* Only bounding boxes are produced; segmentation masks are supported by the
  geometry code and tests but not generated.

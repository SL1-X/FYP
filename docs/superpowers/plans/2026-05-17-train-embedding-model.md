# Train Embedding Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a local SentenceTransformer embedding training CLI that learns from the cleaned English triplet dataset, saves a local model, and prints a JSON summary with lightweight validation metrics.

**Architecture:** Keep the first version as a focused training script under `scripts` with script-local helpers for dataset loading, split filtering, and pairwise evaluation. The script will train a dual-encoder SentenceTransformer on `split=train`, evaluate on `val` / `test` by comparing positive-vs-negative cosine similarity, save the model, and print a compact JSON summary.

**Tech Stack:** Python, `sentence-transformers`, `torch`, existing unittest-based test suite, existing `uv` workflow

---

### Task 1: Add failing tests for embedding training helpers

**Files:**
- Create: `tests/test_train_embedding_model.py`
- Test: `tests/test_train_embedding_model.py`

- [ ] **Step 1: Write the failing tests**

```python
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def load_train_embedding_script():
    script_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "train_embedding_model.py"
    )
    spec = spec_from_file_location("train_embedding_model", script_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestTrainEmbeddingModel(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "id": "train-1",
                "query": "What risk can RAG mitigate?",
                "positive": "RAG can mitigate hallucinations with grounding.",
                "negative": "The paper also compares other retrieval settings.",
                "split": "train",
            },
            {
                "id": "val-1",
                "query": "Which module retrieves documents?",
                "positive": "The retriever module fetches documents.",
                "negative": "The generator module writes the answer.",
                "split": "val",
            },
            {
                "id": "test-1",
                "query": "What does BM25 optimize?",
                "positive": "BM25 improves keyword retrieval ranking.",
                "negative": "This section discusses response formatting only.",
                "split": "test",
            },
        ]

    def test_split_records_groups_rows_by_split(self):
        script = load_train_embedding_script()
        splits = script.split_records(self.rows)
        self.assertEqual([row["id"] for row in splits["train"]], ["train-1"])
        self.assertEqual([row["id"] for row in splits["val"]], ["val-1"])
        self.assertEqual([row["id"] for row in splits["test"]], ["test-1"])

    def test_validate_records_rejects_missing_triplet_fields(self):
        script = load_train_embedding_script()
        with self.assertRaisesRegex(ValueError, "positive"):
            script.validate_records(
                [
                    {
                        "id": "bad-1",
                        "query": "Q",
                        "negative": "N",
                        "split": "train",
                    }
                ]
            )

    def test_pairwise_metrics_prefers_higher_positive_similarity(self):
        script = load_train_embedding_script()

        class FakeModel:
            def encode(self, texts, normalize_embeddings=True):
                mapping = {
                    "q-good": [1.0, 0.0],
                    "p-good": [1.0, 0.0],
                    "n-good": [0.0, 1.0],
                    "q-bad": [1.0, 0.0],
                    "p-bad": [0.0, 1.0],
                    "n-bad": [1.0, 0.0],
                }
                return [mapping[text] for text in texts]

        rows = [
            {"query": "q-good", "positive": "p-good", "negative": "n-good"},
            {"query": "q-bad", "positive": "p-bad", "negative": "n-bad"},
        ]
        metrics = script.compute_pairwise_metrics(FakeModel(), rows)
        self.assertEqual(metrics["pairwise_accuracy"], 0.5)
        self.assertGreater(metrics["avg_positive_similarity"], metrics["avg_negative_similarity"] - 1.0)

    def test_build_summary_includes_counts_and_losses(self):
        script = load_train_embedding_script()
        summary = script.build_summary(
            dataset="data.jsonl",
            output_dir="out",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            epochs=2,
            batch_size=8,
            learning_rate=2e-5,
            train_records=[{"id": "train-1"}],
            val_records=[{"id": "val-1"}],
            test_records=[{"id": "test-1"}],
            epoch_losses=[0.123, 0.111],
            val_metrics={"pairwise_accuracy": 1.0},
            test_metrics={"pairwise_accuracy": 0.5},
        )
        self.assertEqual(summary["train_examples"], 1)
        self.assertEqual(summary["val_examples"], 1)
        self.assertEqual(summary["test_examples"], 1)
        self.assertEqual(summary["train_loss_by_epoch"], [0.123, 0.111])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_train_embedding_model.py`
Expected: FAIL because `scripts/train_embedding_model.py` does not exist yet.

### Task 2: Implement dataset loading, split handling, metrics, and CLI skeleton

**Files:**
- Create: `scripts/train_embedding_model.py`
- Test: `tests/test_train_embedding_model.py`

- [ ] **Step 1: Write minimal JSONL loading and validation helpers**

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path):
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at line {line_number}")
            records.append(row)
    return records


def validate_records(records):
    required = ("query", "positive", "negative", "split")
    for record in records:
        for field in required:
            if not str(record.get(field) or "").strip():
                raise ValueError(f"Missing required field: {field}")
```

- [ ] **Step 2: Add split handling, cosine helper, and evaluation metric**

```python
def split_records(records):
    grouped = {"train": [], "val": [], "test": []}
    for record in records:
        split = str(record.get("split") or "").strip()
        if split in grouped:
            grouped[split].append(record)
    return grouped


def cosine_similarity(a, b):
    import math

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_pairwise_metrics(model, records):
    if not records:
        return None
    queries = [record["query"] for record in records]
    positives = [record["positive"] for record in records]
    negatives = [record["negative"] for record in records]
    query_embeddings = model.encode(queries, normalize_embeddings=True)
    positive_embeddings = model.encode(positives, normalize_embeddings=True)
    negative_embeddings = model.encode(negatives, normalize_embeddings=True)
    positive_scores = [
        cosine_similarity(query_embeddings[idx], positive_embeddings[idx])
        for idx in range(len(records))
    ]
    negative_scores = [
        cosine_similarity(query_embeddings[idx], negative_embeddings[idx])
        for idx in range(len(records))
    ]
    wins = sum(1 for pos, neg in zip(positive_scores, negative_scores) if pos > neg)
    return {
        "pairwise_accuracy": round(wins / len(records), 4),
        "avg_positive_similarity": round(sum(positive_scores) / len(records), 4),
        "avg_negative_similarity": round(sum(negative_scores) / len(records), 4),
    }
```

- [ ] **Step 3: Add summary builder and parser**

```python
def build_summary(
    *,
    dataset,
    output_dir,
    model_name,
    epochs,
    batch_size,
    learning_rate,
    train_records,
    val_records,
    test_records,
    epoch_losses,
    val_metrics,
    test_metrics,
):
    summary = {
        "dataset": dataset,
        "output_dir": output_dir,
        "model_name": model_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "test_examples": len(test_records),
        "train_loss_by_epoch": epoch_losses,
    }
    if val_metrics is not None:
        summary["val_metrics"] = val_metrics
    if test_metrics is not None:
        summary["test_metrics"] = test_metrics
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description="Train a SentenceTransformer embedding model from triplet JSONL")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    return parser
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_train_embedding_model.py`
Expected: PASS

### Task 3: Implement the actual local training path

**Files:**
- Modify: `scripts/train_embedding_model.py`
- Test: `tests/test_train_embedding_model.py`

- [ ] **Step 1: Add a minimal SentenceTransformer training path**

```python
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader


def build_train_examples(records):
    return [
        InputExample(texts=[record["query"], record["positive"], record["negative"]])
        for record in records
    ]


def train_model(model, train_records, *, epochs, batch_size):
    train_examples = build_train_examples(train_records)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=max(1, batch_size))
    train_loss = losses.TripletLoss(model)
    epoch_losses = []
    for _ in range(max(1, epochs)):
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=1,
            warmup_steps=0,
            show_progress_bar=False,
        )
        epoch_losses.append(None)
    return epoch_losses
```

- [ ] **Step 2: Replace placeholder loss values with a simple tracked list**

```python
def train_model(model, train_records, *, epochs, batch_size):
    train_examples = build_train_examples(train_records)
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=max(1, batch_size))
    train_loss = losses.TripletLoss(model)
    epoch_losses = []
    for _ in range(max(1, epochs)):
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=1,
            warmup_steps=0,
            show_progress_bar=False,
        )
        epoch_losses.append("completed")
    return epoch_losses
```

- [ ] **Step 3: Add `main()`**

```python
def main():
    args = build_parser().parse_args()
    records = load_jsonl(args.dataset)
    validate_records(records)
    splits = split_records(records)
    train_records = splits["train"]
    val_records = splits["val"]
    test_records = splits["test"]
    if not train_records:
        raise SystemExit("No training records found in split=train.")

    model = SentenceTransformer(args.model_name)
    epoch_losses = train_model(
        model,
        train_records,
        epochs=max(1, args.epochs),
        batch_size=max(1, args.batch_size),
    )
    model.save(args.output_dir)

    val_metrics = compute_pairwise_metrics(model, val_records)
    test_metrics = compute_pairwise_metrics(model, test_records)
    summary = build_summary(
        dataset=args.dataset,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        epoch_losses=epoch_losses,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
```

- [ ] **Step 4: Run tests again**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_train_embedding_model.py`
Expected: PASS

- [ ] **Step 5: Run CLI help smoke test**

Run: `uv run python /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/train_embedding_model.py --help`
Expected: PASS and show `--dataset`, `--output-dir`, `--model-name`, `--epochs`, `--batch-size`, `--learning-rate`

### Task 4: Document the embedding training workflow

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add README usage section**

```markdown
## Embedding 模型训练

如果你已经得到清洗后的 English triplets，可以直接训练一个本地 SentenceTransformer embedding 模型。

```bash
uv run python scripts/train_embedding_model.py \
  --dataset exports/embedding_triplets_ca942_clean.jsonl \
  --output-dir exports/models/embedding_ca942_minilm \
  --model-name sentence-transformers/all-MiniLM-L6-v2 \
  --epochs 1 \
  --batch-size 8
```

这个 workflow 面向 English triplets 和本地 SentenceTransformer 训练。
```

- [ ] **Step 2: Re-run training-script tests**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_train_embedding_model.py`
Expected: PASS

### Task 5: Final verification before completion

**Files:**
- Create: `scripts/train_embedding_model.py`
- Create: `tests/test_train_embedding_model.py`
- Modify: `README.md`

- [ ] **Step 1: Run the focused verification suite**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_train_embedding_model.py /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_clean_embedding_triplets.py`
Expected: PASS

- [ ] **Step 2: Run CLI help smoke test**

Run: `uv run python /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/train_embedding_model.py --help`
Expected: PASS

- [ ] **Step 3: Verify plan-to-spec coverage**

Check that the implementation includes:

```text
- local SentenceTransformer training CLI
- cleaned triplet dataset input
- split-aware train/val/test handling
- lightweight pairwise evaluation metrics
- saved local model directory
- README example for English local embedding training
```

# Embedding Triplet Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a local builder that converts the existing English retrieval eval dataset plus exported chunks into an embedding training dataset in triplet JSONL format with gold positives and hard-negative passages.

**Architecture:** Keep the data-building logic in a reusable `app/training` module and expose it through a small CLI in `scripts`. The builder will load eval items and exported chunks, collect gold chunk ids, assign stable splits, mine a hard negative from an embedder-ranked candidate list while excluding gold chunks, and fall back to a deterministic easy negative when needed.

**Tech Stack:** Python, `sentence-transformers` SentenceTransformer, existing unittest-based test suite, existing `uv` workflow

---

### Task 1: Add failing tests for embedding dataset behavior

**Files:**
- Create: `tests/test_embedding_dataset.py`
- Test: `tests/test_embedding_dataset.py`

- [ ] **Step 1: Write the failing tests**

```python
import unittest

from app.training.embedding_dataset import (
    build_embedding_triplets,
    collect_gold_chunk_ids,
)


class FakeEmbedder:
    def rank(self, query, documents, top_k):
        ordered = []
        for idx, doc in enumerate(documents):
            score = 1.0 if "wrong" in doc["content"].lower() else 0.5 - idx * 0.01
            ordered.append((doc["chunk_id"], score))
        ordered.sort(key=lambda row: row[1], reverse=True)
        return ordered[:top_k]


class GoldOnlyEmbedder:
    def rank(self, query, documents, top_k):
        return [(doc["chunk_id"], 1.0 - idx * 0.01) for idx, doc in enumerate(documents[:top_k])]


class TestEmbeddingDataset(unittest.TestCase):
    def setUp(self):
        self.dataset = [
            {
                "id": "Q1",
                "category": "factual",
                "question": "What risk can RAG mitigate?",
                "answerability": "answerable",
                "expected_claims": [
                    {
                        "claim_id": "Q1-C1",
                        "claim": "RAG mitigates hallucinations.",
                        "importance": "core",
                        "gold_evidence": [{"chunk_id": "c1"}],
                    },
                    {
                        "claim_id": "Q1-C2",
                        "claim": "This repeats the same evidence.",
                        "importance": "supporting",
                        "gold_evidence": [{"chunk_id": "c1"}],
                    },
                ],
            },
            {
                "id": "Q2",
                "category": "factual",
                "question": "Which module retrieves documents?",
                "answerability": "answerable",
                "expected_claims": [
                    {
                        "claim_id": "Q2-C1",
                        "claim": "The retriever does.",
                        "importance": "core",
                        "gold_evidence": [{"chunk_id": "c2"}],
                    }
                ],
            },
            {
                "id": "Q3",
                "category": "unanswerable",
                "question": "What API key was used?",
                "answerability": "unanswerable",
                "expected_claims": [],
            },
        ]
        self.chunks = [
            {"chunk_id": "c1", "content": "RAG can mitigate hallucinations with grounding."},
            {"chunk_id": "c2", "content": "The retriever module fetches documents."},
            {"chunk_id": "c3", "content": "This wrong passage is top-ranked but not gold."},
        ]

    def test_collect_gold_chunk_ids_deduplicates_claim_evidence(self):
        self.assertEqual(collect_gold_chunk_ids(self.dataset[0]), ["c1"])

    def test_build_embedding_triplets_skips_unanswerable_items(self):
        rows = build_embedding_triplets(self.dataset, self.chunks, embedder=FakeEmbedder(), top_k=3, seed=7)
        self.assertEqual({row["source_item_id"] for row in rows}, {"Q1", "Q2"})

    def test_build_embedding_triplets_uses_hard_negative_when_available(self):
        rows = build_embedding_triplets(self.dataset, self.chunks, embedder=FakeEmbedder(), top_k=3, seed=7)
        row = next(item for item in rows if item["source_item_id"] == "Q1")
        self.assertEqual(row["positive_chunk_id"], "c1")
        self.assertEqual(row["negative_chunk_id"], "c3")
        self.assertEqual(row["negative_type"], "hard")

    def test_build_embedding_triplets_falls_back_to_easy_negative(self):
        rows = build_embedding_triplets(self.dataset[:1], self.chunks[:2], embedder=GoldOnlyEmbedder(), top_k=1, seed=7)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["negative_chunk_id"], "c2")
        self.assertEqual(rows[0]["negative_type"], "easy")

    def test_examples_from_same_source_item_share_split(self):
        rows = build_embedding_triplets(self.dataset, self.chunks, embedder=FakeEmbedder(), top_k=3, seed=7)
        split_by_item = {}
        for row in rows:
            split_by_item.setdefault(row["source_item_id"], row["split"])
            self.assertEqual(split_by_item[row["source_item_id"]], row["split"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_embedding_dataset.py`
Expected: FAIL with `ModuleNotFoundError` or missing symbol failures because `app/training/embedding_dataset.py` does not exist yet.

- [ ] **Step 3: Commit the red test**

```bash
git add tests/test_embedding_dataset.py
git commit -m "test: add embedding triplet dataset coverage"
```

### Task 2: Implement reusable embedding dataset builder

**Files:**
- Create: `app/training/embedding_dataset.py`
- Test: `tests/test_embedding_dataset.py`

- [ ] **Step 1: Write minimal implementation for dataset loading and gold chunk collection**

```python
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


def load_dataset(path):
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Dataset root must be a JSON list.")
    return data


def load_chunks(path):
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    chunks = payload.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("Chunk payload must contain a 'chunks' list.")
    return chunks


def collect_gold_chunk_ids(item):
    ids = []
    for claim in item.get("expected_claims") or []:
        for evidence in claim.get("gold_evidence") or []:
            chunk_id = (evidence.get("chunk_id") or "").strip()
            if chunk_id and chunk_id not in ids:
                ids.append(chunk_id)
    return ids
```

- [ ] **Step 2: Extend implementation with split logic and triplet building**

```python
def _stable_split(item_id):
    digest = hashlib.md5(item_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def build_embedding_triplets(dataset, chunks, *, embedder, top_k=10, seed=42):
    chunk_map = {chunk["chunk_id"]: chunk for chunk in chunks if chunk.get("chunk_id") and chunk.get("content")}
    if not chunk_map:
        raise ValueError("Need at least one exported chunk with chunk_id and content.")

    rows = []
    seen = set()
    rng = random.Random(seed)
    for item in dataset:
        if item.get("answerability") != "answerable":
            continue
        question = (item.get("question") or "").strip()
        if not question:
            continue
        gold_ids = [chunk_id for chunk_id in collect_gold_chunk_ids(item) if chunk_id in chunk_map]
        if not gold_ids:
            continue
        ranked = embedder.rank(question, list(chunk_map.values()), max(top_k, len(gold_ids)))
        hard_negative_id = next((chunk_id for chunk_id, _ in ranked if chunk_id not in gold_ids), None)
        fallback_pool = [chunk_id for chunk_id in chunk_map if chunk_id not in gold_ids]
        easy_negative_id = rng.choice(sorted(fallback_pool)) if fallback_pool else None
        negative_id = hard_negative_id or easy_negative_id
        negative_type = "hard" if hard_negative_id else "easy"
        if not negative_id:
            continue
        for index, positive_id in enumerate(gold_ids):
            key = (item.get("id"), positive_id, negative_id)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "id": f"{item.get('id')}:{index}",
                    "source_item_id": item.get("id"),
                    "split": _stable_split(item.get("id") or ""),
                    "query": question,
                    "positive": chunk_map[positive_id]["content"].strip(),
                    "negative": chunk_map[negative_id]["content"].strip(),
                    "positive_chunk_id": positive_id,
                    "negative_chunk_id": negative_id,
                    "negative_type": negative_type,
                }
            )
    if not rows:
        raise ValueError("Need at least one usable answerable item with resolved gold chunks.")
    return rows
```

- [ ] **Step 3: Add JSONL writer helper**

```python
def write_jsonl(path, records):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_embedding_dataset.py`
Expected: PASS

- [ ] **Step 5: Commit the builder**

```bash
git add app/training/embedding_dataset.py tests/test_embedding_dataset.py
git commit -m "feat: add embedding triplet dataset builder"
```

### Task 3: Add CLI for local dataset generation

**Files:**
- Create: `scripts/build_embedding_train_dataset.py`
- Modify: `app/training/embedding_dataset.py`
- Test: `tests/test_embedding_dataset.py`

- [ ] **Step 1: Write a failing CLI-focused test for summary behavior**

```python
def test_build_embedding_triplets_records_negative_type_counts(self):
    rows = build_embedding_triplets(self.dataset, self.chunks, embedder=FakeEmbedder(), top_k=3, seed=7)
    counts = {}
    for row in rows:
        counts[row["negative_type"]] = counts.get(row["negative_type"], 0) + 1
    self.assertGreaterEqual(counts["hard"], 1)
```

- [ ] **Step 2: Run test to verify current behavior**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_embedding_dataset.py`
Expected: PASS if Task 2 already includes `negative_type`; otherwise FAIL and update the implementation before proceeding.

- [ ] **Step 3: Write minimal CLI implementation**

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.training.embedding_dataset import (
    build_embedding_triplets,
    load_chunks,
    load_dataset,
    write_jsonl,
)


class SentenceTransformerRanker:
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)

    def rank(self, query, documents, top_k):
        texts = [doc["content"] for doc in documents]
        query_vector = self.model.encode(query, normalize_embeddings=True)
        doc_vectors = self.model.encode(texts, normalize_embeddings=True)
        scores = doc_vectors @ query_vector
        ranked = sorted(
            ((documents[idx]["chunk_id"], float(scores[idx])) for idx in range(len(documents))),
            key=lambda row: row[1],
            reverse=True,
        )
        return ranked[:top_k]
```

- [ ] **Step 4: Finish CLI argument parsing and summary output**

```python
def build_parser():
    parser = argparse.ArgumentParser(description="Build embedding triplet dataset from eval data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    return parser


def main():
    args = build_parser().parse_args()
    dataset = load_dataset(args.dataset)
    if args.limit > 0:
        dataset = dataset[: args.limit]
    chunks = load_chunks(args.chunks)
    ranker = SentenceTransformerRanker(args.embedding_model)
    rows = build_embedding_triplets(dataset, chunks, embedder=ranker, top_k=args.top_k, seed=args.seed)
    write_jsonl(args.output, rows)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "chunks": args.chunks,
                "output": args.output,
                "examples": len(rows),
                "splits": dict(Counter(row["split"] for row in rows)),
                "negative_types": dict(Counter(row["negative_type"] for row in rows)),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0
```

- [ ] **Step 5: Run focused verification**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_embedding_dataset.py`
Expected: PASS

- [ ] **Step 6: Run CLI help verification**

Run: `uv run python /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/build_embedding_train_dataset.py --help`
Expected: PASS and show `--dataset`, `--chunks`, `--output`, `--embedding-model`, `--top-k`, `--seed`, and `--limit`

- [ ] **Step 7: Commit the CLI**

```bash
git add scripts/build_embedding_train_dataset.py app/training/embedding_dataset.py tests/test_embedding_dataset.py
git commit -m "feat: add embedding triplet dataset cli"
```

### Task 4: Document the workflow for English retrieval training data

**Files:**
- Modify: `README.md`
- Test: `tests/test_embedding_dataset.py`

- [ ] **Step 1: Add README usage section**

```markdown
## Embedding Triplet Training Data

The project can build an English embedding training dataset in triplet JSONL format from the existing retrieval eval dataset and exported chunks.

### 1. Export chunks with content

```bash
uv run python scripts/export_chunks.py \
  --kb-id ca942ba72cf847abae4a2311d52663d4 \
  --output exports/chunks_ca942_full.json \
  --include-content
```

### 2. Build the triplet dataset

```bash
uv run python scripts/build_embedding_train_dataset.py \
  --dataset eval_dataset_ca942_5docs_advanced.json \
  --chunks exports/chunks_ca942_full.json \
  --output exports/embedding_triplets_ca942.jsonl \
  --embedding-model sentence-transformers/all-MiniLM-L6-v2
```

This workflow is designed for English questions over English source documents.
```

- [ ] **Step 2: Re-run dataset tests**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_embedding_dataset.py`
Expected: PASS

- [ ] **Step 3: Re-run CLI help after documentation changes**

Run: `uv run python /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/build_embedding_train_dataset.py --help`
Expected: PASS

- [ ] **Step 4: Commit the documentation**

```bash
git add README.md
git commit -m "docs: add embedding triplet dataset workflow"
```

### Task 5: Final verification before completion

**Files:**
- Modify: `app/training/embedding_dataset.py`
- Modify: `scripts/build_embedding_train_dataset.py`
- Modify: `README.md`
- Create: `tests/test_embedding_dataset.py`

- [ ] **Step 1: Run the full focused test suite**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_embedding_dataset.py /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_judge_dataset.py`
Expected: PASS

- [ ] **Step 2: Re-run CLI help as the final command-line smoke test**

Run: `uv run python /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/build_embedding_train_dataset.py --help`
Expected: PASS

- [ ] **Step 3: Review plan-to-spec coverage before reporting**

Check that the implementation includes:

```text
- reusable builder in app/training
- CLI in scripts
- stable train/val/test split
- hard-negative and easy-negative behavior
- answerable-only filtering
- README examples for English document QA
```

- [ ] **Step 4: Commit the verified result**

```bash
git add app/training/embedding_dataset.py scripts/build_embedding_train_dataset.py README.md tests/test_embedding_dataset.py
git commit -m "feat: add english embedding triplet dataset builder"
```

# Clean Embedding Triplets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a conservative rule-based cleaner that filters low-quality embedding triplets, writes a cleaned JSONL dataset, and emits a JSON cleaning report for English triplet workflows.

**Architecture:** Keep the first version small and inspectable by implementing the cleaner as a focused CLI script with script-local helpers. The script will load triplet rows from JSONL, apply deterministic drop rules in input order, write kept rows back to JSONL, and write a structured report describing what was removed and why.

**Tech Stack:** Python, existing unittest-based test suite, existing `uv` workflow

---

### Task 1: Add failing tests for triplet cleaning behavior

**Files:**
- Create: `tests/test_clean_embedding_triplets.py`
- Test: `tests/test_clean_embedding_triplets.py`

- [ ] **Step 1: Write the failing tests**

```python
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def load_clean_triplets_script():
    script_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "clean_embedding_triplets.py"
    )
    spec = spec_from_file_location("clean_embedding_triplets", script_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestCleanEmbeddingTriplets(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "id": "keep-1",
                "query": "What risk can RAG mitigate?",
                "positive": "RAG can mitigate hallucinations with grounding.",
                "negative": "This section describes retrieval failures under a different setting.",
                "positive_chunk_id": "p1",
                "negative_chunk_id": "n-keep",
            },
            {
                "id": "drop-short",
                "query": "Who is John Cabot's child?",
                "positive": "John Cabot's son is Sebastian Cabot.",
                "negative": "Cabot.",
                "positive_chunk_id": "p2",
                "negative_chunk_id": "n-short",
            },
            {
                "id": "drop-header",
                "query": "How do BM25 systems compare?",
                "positive": "Pyserini BM25 outperforms rank-bm25 at Recall@3.",
                "negative": "Recall@k rank-bm25 PyseriniBM25 PyseriniGain(%)",
                "positive_chunk_id": "p3",
                "negative_chunk_id": "n-header",
            },
            {
                "id": "reuse-1",
                "query": "Q1",
                "positive": "P1",
                "negative": "A long enough negative passage about another result in the paper.",
                "positive_chunk_id": "p4",
                "negative_chunk_id": "n-reuse",
            },
            {
                "id": "reuse-2",
                "query": "Q2",
                "positive": "P2",
                "negative": "A long enough negative passage about another result in the paper.",
                "positive_chunk_id": "p5",
                "negative_chunk_id": "n-reuse",
            },
            {
                "id": "reuse-3",
                "query": "Q3",
                "positive": "P3",
                "negative": "A long enough negative passage about another result in the paper.",
                "positive_chunk_id": "p6",
                "negative_chunk_id": "n-reuse",
            },
        ]

    def test_clean_rows_drops_short_negative(self):
        script = load_clean_triplets_script()
        kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=10,
            max_negative_reuse=3,
        )
        kept_ids = [row["id"] for row in kept]
        self.assertNotIn("drop-short", kept_ids)
        self.assertEqual(report["drop_reasons"]["short_negative"], 1)

    def test_clean_rows_drops_header_like_negative(self):
        script = load_clean_triplets_script()
        kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=3,
            max_negative_reuse=3,
        )
        kept_ids = [row["id"] for row in kept]
        self.assertNotIn("drop-header", kept_ids)
        self.assertEqual(report["drop_reasons"]["fragment_negative"], 1)

    def test_clean_rows_enforces_negative_reuse_cap_in_input_order(self):
        script = load_clean_triplets_script()
        kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=3,
            max_negative_reuse=2,
        )
        kept_ids = [row["id"] for row in kept]
        self.assertIn("reuse-1", kept_ids)
        self.assertIn("reuse-2", kept_ids)
        self.assertNotIn("reuse-3", kept_ids)
        self.assertEqual(report["drop_reasons"]["negative_reuse_cap"], 1)

    def test_clean_rows_preserves_valid_rows(self):
        script = load_clean_triplets_script()
        kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=10,
            max_negative_reuse=3,
        )
        kept_ids = [row["id"] for row in kept]
        self.assertIn("keep-1", kept_ids)
        self.assertGreater(report["kept_rows"], 0)

    def test_clean_rows_reports_dropped_examples(self):
        script = load_clean_triplets_script()
        _kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=10,
            max_negative_reuse=2,
        )
        dropped = {item["id"]: item["reason"] for item in report["dropped_examples"]}
        self.assertEqual(dropped["drop-short"], "short_negative")
        self.assertEqual(dropped["reuse-3"], "negative_reuse_cap")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_clean_embedding_triplets.py`
Expected: FAIL with missing script/module errors because `scripts/clean_embedding_triplets.py` does not exist yet.

### Task 2: Implement the cleaner CLI and filtering helpers

**Files:**
- Create: `scripts/clean_embedding_triplets.py`
- Test: `tests/test_clean_embedding_triplets.py`

- [ ] **Step 1: Write minimal row loading and token counting helpers**

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def load_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at line {line_number}") from exc
            rows.append(row)
    if not rows:
        raise ValueError("Input dataset is empty.")
    return rows


def token_count(text):
    return len(re.findall(r"[A-Za-z0-9_]+", text or ""))
```

- [ ] **Step 2: Add conservative fragment detection and cleaning logic**

```python
def is_fragment_negative(text):
    normalized = " ".join((text or "").split())
    if not normalized:
        return True
    if token_count(normalized) < 8:
        return True
    lowered = normalized.lower()
    if lowered.startswith("recall@k ") and "pyserini" in lowered:
        return True
    return False


def clean_rows(rows, *, min_negative_tokens=10, max_negative_reuse=3):
    kept = []
    dropped_examples = []
    drop_reasons = Counter()
    negative_counts = Counter()

    for row in rows:
        negative = str(row.get("negative") or "")
        negative_chunk_id = str(row.get("negative_chunk_id") or "")
        row_id = str(row.get("id") or "")

        if token_count(negative) < min_negative_tokens:
            drop_reasons["short_negative"] += 1
            dropped_examples.append({"id": row_id, "negative_chunk_id": negative_chunk_id, "reason": "short_negative"})
            continue

        if is_fragment_negative(negative):
            drop_reasons["fragment_negative"] += 1
            dropped_examples.append({"id": row_id, "negative_chunk_id": negative_chunk_id, "reason": "fragment_negative"})
            continue

        if negative_counts[negative_chunk_id] >= max_negative_reuse:
            drop_reasons["negative_reuse_cap"] += 1
            dropped_examples.append({"id": row_id, "negative_chunk_id": negative_chunk_id, "reason": "negative_reuse_cap"})
            continue

        negative_counts[negative_chunk_id] += 1
        kept.append(row)

    report = {
        "total_rows": len(rows),
        "kept_rows": len(kept),
        "dropped_rows": len(rows) - len(kept),
        "drop_reasons": dict(drop_reasons),
        "dropped_examples": dropped_examples,
    }
    return kept, report
```

- [ ] **Step 3: Add report writing and CLI entrypoint**

```python
def write_jsonl(path, rows):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\\n")


def write_json(path, payload):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_parser():
    parser = argparse.ArgumentParser(description="Clean embedding triplet JSONL with conservative rules")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--min-negative-tokens", type=int, default=10)
    parser.add_argument("--max-negative-reuse", type=int, default=3)
    return parser


def main():
    args = build_parser().parse_args()
    rows = load_jsonl(args.input)
    kept, report = clean_rows(
        rows,
        min_negative_tokens=args.min_negative_tokens,
        max_negative_reuse=args.max_negative_reuse,
    )
    write_jsonl(args.output, kept)
    full_report = {
        "input_path": args.input,
        "output_path": args.output,
        "report_path": args.report,
        **report,
    }
    write_json(args.report, full_report)
    print(json.dumps(full_report, ensure_ascii=False))
    return 0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_clean_embedding_triplets.py`
Expected: PASS

### Task 3: Add report and output file coverage

**Files:**
- Modify: `tests/test_clean_embedding_triplets.py`
- Modify: `scripts/clean_embedding_triplets.py`

- [ ] **Step 1: Add a failing test for report path metadata**

```python
def test_build_report_includes_paths_and_counts(self):
    script = load_clean_triplets_script()
    kept, report = script.clean_rows(self.rows, min_negative_tokens=10, max_negative_reuse=2)
    full_report = script.build_report(
        input_path="in.jsonl",
        output_path="out.jsonl",
        report_path="report.json",
        kept_rows=kept,
        report=report,
    )
    self.assertEqual(full_report["input_path"], "in.jsonl")
    self.assertEqual(full_report["output_path"], "out.jsonl")
    self.assertEqual(full_report["report_path"], "report.json")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_clean_embedding_triplets.py`
Expected: FAIL because `build_report` does not exist yet.

- [ ] **Step 3: Implement the minimal report builder**

```python
def build_report(*, input_path, output_path, report_path, kept_rows, report):
    return {
        "input_path": input_path,
        "output_path": output_path,
        "report_path": report_path,
        "total_rows": report["total_rows"],
        "kept_rows": len(kept_rows),
        "dropped_rows": report["dropped_rows"],
        "drop_reasons": report["drop_reasons"],
        "dropped_examples": report["dropped_examples"],
    }
```

- [ ] **Step 4: Use the report builder in `main()`**

```python
full_report = build_report(
    input_path=args.input,
    output_path=args.output,
    report_path=args.report,
    kept_rows=kept,
    report=report,
)
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_clean_embedding_triplets.py`
Expected: PASS

### Task 4: Document the cleaning workflow

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add README usage section**

```markdown
## Embedding Triplet 清洗

如果你已经生成了 embedding triplets，可以在训练前先做一次保守规则清洗，输出一份 cleaned JSONL 和一份删除报告。这个 cleaner 面向 English triplets，优先删除明显过短、碎片化、或重复过多的 negative。

```bash
uv run python scripts/clean_embedding_triplets.py \
  --input exports/embedding_triplets_ca942.jsonl \
  --output exports/embedding_triplets_ca942_clean.jsonl \
  --report exports/embedding_triplets_ca942_clean_report.json
```
```

- [ ] **Step 2: Run existing cleaner tests**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_clean_embedding_triplets.py`
Expected: PASS

### Task 5: Final verification before completion

**Files:**
- Create: `scripts/clean_embedding_triplets.py`
- Create: `tests/test_clean_embedding_triplets.py`
- Modify: `README.md`

- [ ] **Step 1: Run the full focused verification suite**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_clean_embedding_triplets.py /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_embedding_dataset.py`
Expected: PASS

- [ ] **Step 2: Run cleaner CLI help smoke test**

Run: `uv run python /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/clean_embedding_triplets.py --help`
Expected: PASS and show `--input`, `--output`, `--report`, `--min-negative-tokens`, and `--max-negative-reuse`

- [ ] **Step 3: Verify plan-to-spec coverage**

Check that the implementation includes:

```text
- cleaned jsonl output
- report json output
- short-negative filtering
- fragment/header filtering
- negative reuse cap
- deterministic input-order behavior
- README example for English triplet cleaning
```

# Build Eval Annotation Draft Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a doc-first draft builder that emits eval-like JSON annotation drafts for English document QA labeling, plus a short annotation guide and README usage notes.

**Architecture:** Keep the first version simple and script-local. Reuse the existing Chroma export pattern to load chunks by `kb_id`, then apply deterministic helpers for grouping, chunk filtering, stable draft ID generation, and eval-like item emission. Pair that with unittest coverage using fake chunk payloads so no live vector database is needed for tests.

**Tech Stack:** Python, `argparse`, `json`, `pathlib`, existing `chromadb` access pattern, existing `unittest` suite, `uv run python`

---

### Task 1: Add failing tests for draft-building helpers

**Files:**
- Create: `tests/test_build_eval_annotation_draft.py`
- Test: `tests/test_build_eval_annotation_draft.py`

- [ ] **Step 1: Write the failing tests**

```python
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def load_script():
    script_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "build_eval_annotation_draft.py"
    )
    spec = spec_from_file_location("build_eval_annotation_draft", script_path)
    module = module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestBuildEvalAnnotationDraft(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "doc_id": "doc-a",
                "doc_name": "paper-a.pdf",
                "chunk_id": "doc-a_c1",
                "chunk_level": "child",
                "chunk_index": 1,
                "content": "This chunk explains retrieval-augmented generation in detail.",
            },
            {
                "doc_id": "doc-a",
                "doc_name": "paper-a.pdf",
                "chunk_id": "doc-a_p0",
                "chunk_level": "parent",
                "chunk_index": 0,
                "content": "Parent chunk that should lose to child chunks.",
            },
            {
                "doc_id": "doc-b",
                "doc_name": "paper-b.pdf",
                "chunk_id": "doc-b_c1",
                "chunk_level": "child",
                "chunk_index": 0,
                "content": "This chunk explains why retrievers improve grounding quality.",
            },
            {
                "doc_id": "doc-c",
                "doc_name": "paper-c.pdf",
                "chunk_id": "doc-c_c1",
                "chunk_level": "child",
                "chunk_index": 0,
                "content": "tiny",
            },
        ]

    def test_group_chunks_by_document_keeps_documents_separate(self):
        script = load_script()
        grouped = script.group_chunks_by_document(self.chunks)
        self.assertEqual(list(grouped.keys()), ["doc-a", "doc-b", "doc-c"])
        self.assertEqual(len(grouped["doc-a"]), 2)

    def test_select_representative_chunks_prefers_child_and_filters_short_content(self):
        script = load_script()
        grouped = script.group_chunks_by_document(self.chunks)
        selected = script.select_representative_chunks(
            grouped["doc-a"],
            questions_per_doc=1,
            min_chars=20,
        )
        self.assertEqual([chunk["chunk_id"] for chunk in selected], ["doc-a_c1"])

    def test_build_draft_items_emits_eval_like_schema(self):
        script = load_script()
        items = script.build_draft_items(
            chunks_by_doc={
                "doc-a": [self.chunks[0]],
            },
            kb_id="6e149b78cd22477ead4b1661032c364f",
            questions_per_doc=1,
            min_chars=20,
        )
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item["category"], "factual")
        self.assertEqual(item["question"], "")
        self.assertEqual(item["answerability"], "answerable")
        self.assertEqual(item["ideal_answer"], "")
        self.assertEqual(item["expected_claims"][0]["claim"], "")
        self.assertEqual(
            item["expected_claims"][0]["gold_evidence"][0]["chunk_id"],
            "doc-a_c1",
        )

    def test_build_draft_items_generates_stable_ids(self):
        script = load_script()
        items = script.build_draft_items(
            chunks_by_doc={
                "doc-a": [self.chunks[0]],
                "doc-b": [self.chunks[2]],
            },
            kb_id="6e149b78cd22477ead4b1661032c364f",
            questions_per_doc=1,
            min_chars=20,
        )
        self.assertEqual([item["id"] for item in items], ["KB6E-D001-Q01", "KB6E-D002-Q01"])

    def test_build_draft_items_skips_documents_without_usable_chunks(self):
        script = load_script()
        items = script.build_draft_items(
            chunks_by_doc={
                "doc-c": [self.chunks[3]],
            },
            kb_id="6e149b78cd22477ead4b1661032c364f",
            questions_per_doc=1,
            min_chars=20,
        )
        self.assertEqual(items, [])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_build_eval_annotation_draft.py`
Expected: FAIL because `scripts/build_eval_annotation_draft.py` does not exist yet.

### Task 2: Implement the draft builder script

**Files:**
- Create: `scripts/build_eval_annotation_draft.py`
- Test: `tests/test_build_eval_annotation_draft.py`

- [ ] **Step 1: Write minimal helper functions**

```python
def group_chunks_by_document(chunks):
    grouped = {}
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id") or "").strip()
        if not doc_id:
            continue
        grouped.setdefault(doc_id, []).append(chunk)
    return grouped


def is_usable_chunk(chunk, *, min_chars):
    content = str(chunk.get("content") or "").strip()
    return len(content) >= min_chars


def sort_document_chunks(chunks):
    def sort_key(chunk):
        chunk_level = str(chunk.get("chunk_level") or "")
        child_rank = 0 if chunk_level == "child" else 1
        chunk_index = int(chunk.get("chunk_index") or 0)
        chunk_id = str(chunk.get("chunk_id") or "")
        return (child_rank, chunk_index, chunk_id)

    return sorted(chunks, key=sort_key)


def select_representative_chunks(chunks, *, questions_per_doc, min_chars):
    usable = [chunk for chunk in sort_document_chunks(chunks) if is_usable_chunk(chunk, min_chars=min_chars)]
    return usable[:questions_per_doc]
```

- [ ] **Step 2: Write draft item builders**

```python
def build_kb_prefix(kb_id):
    compact = str(kb_id).strip()[:2].upper()
    return f"KB{compact}"


def build_draft_item(*, kb_prefix, doc_index, question_index, chunk):
    item_id = f"{kb_prefix}-D{doc_index:03d}-Q{question_index:02d}"
    claim_id = f"{item_id}-C1"
    return {
        "id": item_id,
        "category": "factual",
        "question": "",
        "answerability": "answerable",
        "expected_claims": [
            {
                "claim_id": claim_id,
                "claim": "",
                "importance": "core",
                "gold_evidence": [
                    {
                        "doc_id": chunk.get("doc_id"),
                        "doc_name": chunk.get("doc_name"),
                        "chunk_id": chunk.get("chunk_id"),
                        "evidence_text": chunk.get("content") or "",
                    }
                ],
            }
        ],
        "ideal_answer": "",
    }


def build_draft_items(*, chunks_by_doc, kb_id, questions_per_doc, min_chars):
    items = []
    kb_prefix = build_kb_prefix(kb_id)
    for doc_index, (doc_id, chunks) in enumerate(chunks_by_doc.items(), start=1):
        selected = select_representative_chunks(
            chunks,
            questions_per_doc=questions_per_doc,
            min_chars=min_chars,
        )
        for question_index, chunk in enumerate(selected, start=1):
            items.append(
                build_draft_item(
                    kb_prefix=kb_prefix,
                    doc_index=doc_index,
                    question_index=question_index,
                    chunk=chunk,
                )
            )
    return items
```

- [ ] **Step 3: Add Chroma loading, CLI, summary, and JSON output**

```python
def load_chunks_for_kb(kb_id, *, persist_dir):
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_collection(name=f"kb_{kb_id}")
    result = collection.get(include=["documents", "metadatas"])
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    chunks = []
    for index, chunk_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) else {}
        content = documents[index] if index < len(documents) else ""
        chunks.append(
            {
                "chunk_id": metadata.get("chunk_id") or chunk_id,
                "doc_id": metadata.get("doc_id"),
                "doc_name": metadata.get("doc_name"),
                "chunk_level": metadata.get("chunk_level"),
                "chunk_index": metadata.get("chunk_index"),
                "content": content or "",
            }
        )
    return chunks


def write_json(path, items):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def build_summary(*, kb_id, chunks, items, documents_seen, documents_used, output):
    return {
        "kb_id": kb_id,
        "chunks": len(chunks),
        "documents_seen": documents_seen,
        "documents_used": documents_used,
        "draft_items": len(items),
        "output": output,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_build_eval_annotation_draft.py`
Expected: PASS

### Task 3: Add CLI and output contract coverage

**Files:**
- Modify: `tests/test_build_eval_annotation_draft.py`
- Test: `tests/test_build_eval_annotation_draft.py`

- [ ] **Step 1: Add parser/help and summary tests**

```python
    def test_build_kb_prefix_uses_kb_id_start(self):
        script = load_script()
        self.assertEqual(
            script.build_kb_prefix("6e149b78cd22477ead4b1661032c364f"),
            "KB6E",
        )

    def test_build_summary_counts_documents_and_items(self):
        script = load_script()
        summary = script.build_summary(
            kb_id="6e149b78cd22477ead4b1661032c364f",
            chunks=[{"chunk_id": "c1"}, {"chunk_id": "c2"}],
            items=[{"id": "KB6E-D001-Q01"}],
            documents_seen=2,
            documents_used=1,
            output="exports/draft.json",
        )
        self.assertEqual(summary["draft_items"], 1)
        self.assertEqual(summary["documents_seen"], 2)
        self.assertEqual(summary["documents_used"], 1)

    def test_parser_help_mentions_required_kb_and_output_args(self):
        script = load_script()
        help_text = script.build_parser().format_help()
        self.assertIn("--kb-id", help_text)
        self.assertIn("--output", help_text)
```

- [ ] **Step 2: Run test to verify it fails for the new assertions**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_build_eval_annotation_draft.py`
Expected: FAIL until helper or parser coverage is complete.

- [ ] **Step 3: Implement the missing parser and summary details**

```python
def build_parser():
    parser = argparse.ArgumentParser(
        description="Build eval annotation drafts from an existing knowledge base",
    )
    parser.add_argument("--kb-id", required=True, help="Knowledge base ID")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--doc-limit", type=int, default=0, help="Optional max number of documents")
    parser.add_argument("--questions-per-doc", type=int, default=2, help="Draft questions per document")
    parser.add_argument("--min-chars", type=int, default=200, help="Minimum chunk length")
    parser.add_argument(
        "--persist-dir",
        default=Config.CHROMA_PERSIST_DIRECTORY,
        help="Chroma persist directory",
    )
    return parser
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_build_eval_annotation_draft.py`
Expected: PASS

### Task 4: Add annotation guide

**Files:**
- Create: `docs/annotation_guide_eval_draft.md`

- [ ] **Step 1: Write the guide**

```md
# Eval Draft Annotation Guide

Use this guide to turn a draft eval file into a high-quality English QA dataset.

## What To Fill

- `question`: Write a natural English user question.
- `expected_claims[].claim`: Write the core answer claim in concise English.
- `expected_claims[].gold_evidence`: Keep only chunks that truly support the claim.
- `ideal_answer`: Write a short direct answer in English.

## Writing Rules

- Prefer realistic user questions over section-title restatements.
- Keep each question narrow and answerable from the cited evidence.
- Avoid multi-hop questions in the first pass.
- Do not leave weak or only loosely related evidence in `gold_evidence`.
- If a question is intentionally unanswerable, mark `answerability` accordingly.
```

- [ ] **Step 2: Sanity-check the guide for consistency with the eval schema**

Run: `sed -n '1,220p' /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/docs/annotation_guide_eval_draft.md`
Expected: The guide references the same fields emitted by the draft builder.

### Task 5: Document the workflow in README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add a short section after the embedding training workflow**

```md
## Eval Annotation Drafts

If you upload new English documents and do not yet have an eval dataset, you can bootstrap a manual annotation file directly from the knowledge base.

```bash
uv run python scripts/build_eval_annotation_draft.py \
  --kb-id 6e149b78cd22477ead4b1661032c364f \
  --output exports/eval_annotation_draft_6e149b78.json \
  --questions-per-doc 2 \
  --min-chars 200
```

The output stays close to the existing eval dataset schema, so once you fill in the English questions, claims, and ideal answers, you can reuse it for retrieval eval and embedding triplet generation.
```

- [ ] **Step 2: Verify the inserted section reads cleanly with surrounding docs**

Run: `sed -n '176,280p' /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/README.md`
Expected: The new section appears after the existing English embedding workflow and points to the annotation guide.

### Task 6: End-to-end verification with the real knowledge base

**Files:**
- Test: `tests/test_build_eval_annotation_draft.py`
- Run: `scripts/build_eval_annotation_draft.py`

- [ ] **Step 1: Run the focused test suite**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_build_eval_annotation_draft.py`
Expected: PASS

- [ ] **Step 2: Run CLI help**

Run: `uv run python /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/build_eval_annotation_draft.py --help`
Expected: Usage text with `--kb-id`, `--output`, `--doc-limit`, `--questions-per-doc`, and `--min-chars`

- [ ] **Step 3: Generate a real draft file from the uploaded knowledge base**

Run: `uv run python /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/build_eval_annotation_draft.py --kb-id 6e149b78cd22477ead4b1661032c364f --output /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/exports/eval_annotation_draft_6e149b78.json --questions-per-doc 2 --min-chars 200`
Expected: JSON summary showing document count and draft item count, plus a new draft file in `exports/`

- [ ] **Step 4: Spot-check the generated draft**

Run: `sed -n '1,220p' /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/exports/eval_annotation_draft_6e149b78.json`
Expected: Eval-like items with blank `question` / `ideal_answer` fields and prefilled `gold_evidence`

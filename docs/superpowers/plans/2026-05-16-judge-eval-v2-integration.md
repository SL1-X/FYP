# Judge Eval V2 Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the trained cross-encoder judge model to the offline `run_eval_v2.py` report so evaluation runs can compare retrieval settings with an additional learned support signal.

**Architecture:** Keep the existing heuristic evaluator untouched as the primary scorer and attach the judge as an optional secondary scorer. Implement a reusable judge service for scoring question-evidence-answer triples, then thread its outputs into per-item eval results and summary metrics when a model path is provided.

**Tech Stack:** Python, `sentence-transformers` CrossEncoder, existing unittest-based test suite

---

### Task 1: Add reusable judge service helpers

**Files:**
- Create: `app/services/judge_evaluator_service.py`
- Test: `tests/test_judge_evaluator_service.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_build_evidence_text_from_sources_prefers_unique_content():
    sources = [
        {"content": "alpha", "chunk_id": "c1"},
        {"content": "alpha", "chunk_id": "c2"},
        {"content": "beta", "chunk_id": "c3"},
    ]
    evidence = build_evidence_text_from_sources(sources, max_sources=3)
    self.assertEqual(evidence, "alpha\n\nbeta")

def test_summarize_judge_evaluations_aggregates_enabled_rows():
    rows = [
        {"answerability": "answerable", "judge_eval": {"enabled": True, "score": 0.9, "passed": True}},
        {"answerability": "unanswerable", "judge_eval": {"enabled": True, "score": 0.1, "passed": False}},
    ]
    summary = summarize_judge_evaluations(rows)
    self.assertTrue(summary["enabled"])
    self.assertEqual(summary["count"], 2)
    self.assertAlmostEqual(summary["avg_score"], 0.5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_judge_evaluator_service.py`
Expected: FAIL with `ModuleNotFoundError` or missing helper failures because the judge service does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
def build_evidence_text_from_sources(sources, max_sources=5):
    texts = []
    seen = set()
    for source in sources[:max_sources]:
        text = (source.get("content") or "").strip()
        if text and text not in seen:
            seen.add(text)
            texts.append(text)
    return "\n\n".join(texts)

def summarize_judge_evaluations(rows):
    enabled_rows = [row for row in rows if (row.get("judge_eval") or {}).get("enabled")]
    ...
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_judge_evaluator_service.py`
Expected: PASS

### Task 2: Thread judge outputs into offline eval

**Files:**
- Modify: `scripts/run_eval_v2.py`
- Test: `tests/test_judge_evaluator_service.py`

- [ ] **Step 1: Write the failing integration assertion**

```python
judge = CrossEncoderJudgeEvaluator(model_path="dummy", threshold=0.5, model=FakeModel([0.8]))
result = judge.evaluate(question="q", answer="a", sources=[{"content": "evidence"}])
self.assertTrue(result["passed"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_judge_evaluator_service.py`
Expected: FAIL because the evaluator class or evaluation result shape is missing.

- [ ] **Step 3: Write minimal implementation**

```python
class CrossEncoderJudgeEvaluator:
    def evaluate(self, question, answer, sources):
        left = format_cross_encoder_left_text(question, build_evidence_text_from_sources(sources))
        score = float(self.model.predict([[left, answer]])[0])
        return {"enabled": True, "score": round(score, 4), "passed": score >= self.threshold}
```

- [ ] **Step 4: Update `run_eval_v2.py`**

```python
parser.add_argument("--judge-model-dir", default=None)
parser.add_argument("--judge-threshold", type=float, default=0.5)
...
judge_evaluator = CrossEncoderJudgeEvaluator(...) if args.judge_model_dir else None
...
judge_eval = judge_evaluator.evaluate(...) if judge_evaluator else {"enabled": False}
...
summary["judge"] = summarize_judge_evaluations(...)
```

- [ ] **Step 5: Run focused verification**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_judge_evaluator_service.py`
Expected: PASS

### Task 3: Verify end-to-end CLI behavior

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Run existing dataset unit tests**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_judge_dataset.py`
Expected: PASS

- [ ] **Step 2: Run the offline eval script help output**

Run: `uv run python /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/scripts/run_eval_v2.py --help`
Expected: PASS and show `--judge-model-dir` plus `--judge-threshold`

- [ ] **Step 3: Document how to enable the judge in offline eval**

```bash
uv run python scripts/run_eval_v2.py \
  --dataset eval_dataset_ca942_5docs_advanced.json \
  --kb-id ca942ba72cf847abae4a2311d52663d4 \
  --judge-model-dir exports/models/judge_ca942_5docs_advanced_minilm
```

- [ ] **Step 4: Re-run the new judge service tests**

Run: `uv run python -m unittest /Users/sherlock/Desktop/RAG/smart_rag_v4_settings/tests/test_judge_evaluator_service.py`
Expected: PASS

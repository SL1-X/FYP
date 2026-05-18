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
- Do not leave weak or loosely related evidence in `gold_evidence`.
- If a question is intentionally unanswerable, change `answerability` accordingly.

## Suggested First Pass

- Start with factual English questions before broader analytical ones.
- Keep one main claim per draft item unless the answer clearly needs multiple claims.
- Rewrite or delete candidate evidence if it does not actually support the question you wrote.
- Keep `ideal_answer` short enough that it could plausibly be returned by a RAG system.

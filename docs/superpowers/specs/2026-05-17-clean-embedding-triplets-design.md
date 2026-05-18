# Clean Embedding Triplets Design

## Goal

Add a local cleaning workflow for embedding triplet datasets that:

- removes clearly low-quality triplets from an existing JSONL dataset
- writes a cleaned JSONL output
- writes a machine-readable cleaning report

The target use case is the existing English document question answering workflow, where triplets are already generated and need a lightweight quality pass before embedding fine-tuning.

## Scope

This design covers:

- a cleaning module or script-local helpers for filtering existing triplet JSONL rows
- a CLI script for cleaning and reporting
- unit tests for deterministic filtering behavior
- README usage documentation

This design does not cover:

- regenerating negatives
- embedding retraining
- multilingual heuristics
- semantic scoring with an LLM or judge model

## Inputs

The cleaner will consume:

- an existing embedding triplet JSONL file

Each input row is expected to contain at least:

- `id`
- `query`
- `positive`
- `negative`
- `positive_chunk_id`
- `negative_chunk_id`

## Outputs

The workflow will produce two files:

1. cleaned triplets JSONL
2. cleaning report JSON

### Cleaned JSONL

The cleaned JSONL will preserve the original row schema for kept rows.

### Report JSON

The report will include:

- `input_path`
- `output_path`
- `report_path`
- `total_rows`
- `kept_rows`
- `dropped_rows`
- `drop_reasons`
- `dropped_examples`

`dropped_examples` will store compact trace rows with:

- `id`
- `negative_chunk_id`
- `reason`

## Recommended Approach

Use deterministic rule-based filtering with a deletion report.

Why this approach:

- it is explainable
- it is easy to reproduce
- it avoids silently mutating negatives
- it is a good first pass before considering re-sampling

## Filtering Rules

The first version will only remove high-confidence low-quality negatives.

### Rule 1: Short negative text

Drop rows where the negative text is too short to be useful.

Default rule:

- negative token count `< 10`

### Rule 2: Fragment-like or header-like negative text

Drop rows where the negative text looks like a fragment rather than a real passage.

The first version should detect simple high-confidence cases such as:

- extremely short header-like strings
- mostly label-only text
- obvious table-header fragments

The rule should stay conservative. If a fragment detector is uncertain, prefer keeping the row.

### Rule 3: Overused negative chunk ids

Limit repeated reuse of the same `negative_chunk_id`.

Default rule:

- keep at most `3` rows per `negative_chunk_id`

When more than the cap are present, keep the earliest rows in input order and drop the rest with a dedicated reason.

## Determinism

Cleaning must be deterministic:

- input-order stable
- no randomness
- repeated runs with the same parameters produce the same outputs

## Components

### `scripts/clean_embedding_triplets.py`

Add a CLI entrypoint that:

- reads input JSONL
- applies filtering rules
- writes cleaned JSONL
- writes JSON report
- prints a compact JSON summary to stdout

Planned CLI arguments:

- `--input`
- `--output`
- `--report`
- `--min-negative-tokens`
- `--max-negative-reuse`

### Optional helper module

If the filtering logic becomes non-trivial, it may live in:

- `app/training/embedding_triplet_cleaner.py`

This is optional. The implementation may stay in the script if it remains small and focused.

## Error Handling

Fail fast for:

- missing input file
- malformed JSONL rows
- empty input dataset

Do not fail just because every row is dropped. That should produce:

- an empty cleaned JSONL
- a report showing zero kept rows

## Testing

Unit tests should cover:

- dropping rows with very short negatives
- dropping rows with obvious fragment/header negatives
- enforcing negative reuse caps
- preserving rows that do not match any drop rule
- deterministic kept/dropped ordering
- correct report counts and dropped-example reasons

Tests should use small in-memory row fixtures and avoid any model dependency.

## Documentation

Update `README.md` with:

- a short description of triplet cleaning
- an example command for cleaning `exports/embedding_triplets_ca942.jsonl`
- a note that the cleaner is a conservative rule-based pass for English triplets

## Constraints And Notes

- Keep the first version simple and inspectable.
- Prefer false negatives over false positives when filtering ambiguous rows.
- Do not mix cleaning with negative re-sampling in this first version.

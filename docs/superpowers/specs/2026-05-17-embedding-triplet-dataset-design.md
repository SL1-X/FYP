# Embedding Triplet Dataset Design

## Goal

Add a local dataset builder that converts the existing English retrieval evaluation dataset into an embedding training dataset in triplet format:

- `query`
- `positive`
- `negative`

The target use case is English document question answering over English source documents. The generated dataset should be suitable for Sentence Transformers style embedding fine-tuning, especially for retrieval ranking improvements.

## Scope

This design covers:

- a new dataset-building module under `app/training`
- a new CLI script under `scripts`
- unit tests for deterministic data-building behavior
- README usage documentation

This design does not cover:

- the actual embedding fine-tuning script
- online serving changes
- multilingual handling

## Inputs

The builder will consume:

- an eval dataset JSON file with `question`, `answerability`, and `expected_claims[].gold_evidence[].chunk_id`
- an exported chunks JSON file produced by `scripts/export_chunks.py`
- an embedding model name used only for mining hard negatives

The implementation assumes:

- questions are English
- chunk content is English
- answerable items contain at least one valid gold evidence chunk

## Output Format

The output will be JSONL. Each line is one triplet example with metadata:

```json
{
  "id": "CA942-F001:0",
  "source_item_id": "CA942-F001",
  "split": "train",
  "query": "According to The Chronicles of RAG paper, what risk can RAG help mitigate?",
  "positive": "RAG has become one of the most popular paradigms ... mitigate against hallucinations.",
  "negative": "...",
  "positive_chunk_id": "a7ee53903eff4e419191484b3155b5b0_c1",
  "negative_chunk_id": "...",
  "negative_type": "hard"
}
```

## Recommended Approach

Use gold evidence for positives and retrieval-mined hard negatives for negatives.

Why this approach:

- it matches the real retrieval problem better than random negatives alone
- it reuses the project's existing eval dataset and chunk export flow
- it keeps the implementation local and deterministic enough to test

Fallback behavior:

- if no hard negative is available for a query, use a random non-gold chunk as an `easy` negative
- if an item is unanswerable, skip it instead of inventing a positive passage

## Data Construction Rules

### Source item filtering

Only include items where:

- `answerability == "answerable"`
- `question` is non-empty
- at least one gold chunk id resolves to exported chunk content

Skip items that fail these rules.

### Positive construction

For each answerable item:

- collect unique gold chunk ids from all claims
- resolve each chunk id against the exported chunks map
- create one or more triplets using chunk content as the `positive`

The initial implementation will use one example per positive chunk so that multi-evidence questions can contribute multiple triplets.

### Negative construction

For each source item and positive chunk:

1. embed the query with the configured embedding model
2. retrieve top candidates from the exported chunk pool
3. remove all gold chunk ids for that source item
4. choose the highest-ranked remaining chunk as the hard negative

If no hard negative remains, sample a non-gold chunk deterministically from the chunk pool and mark it as `easy`.

### Split strategy

Use a stable hash of `source_item_id` to assign `train`, `val`, or `test`.

All examples derived from the same source item must share the same split to avoid leakage.

### Deduplication

Deduplicate on:

- `source_item_id`
- `positive_chunk_id`
- `negative_chunk_id`

This avoids repeated triplets when multiple claims reference the same evidence.

## Components

### `app/training/embedding_dataset.py`

Add a focused training-data module that provides:

- `load_dataset(path)`
- `load_chunks(path)`
- `collect_gold_chunk_ids(item)`
- `build_embedding_triplets(...)`
- `write_jsonl(path, records)`

The module should contain the deterministic split logic and the data assembly rules. It should not depend on Flask app startup.

### `scripts/build_embedding_train_dataset.py`

Add a CLI entrypoint that:

- parses input arguments
- loads eval dataset and chunk export
- initializes a SentenceTransformer model
- builds triplets
- writes JSONL
- prints a compact summary with counts by split and negative type

Planned CLI arguments:

- `--dataset`
- `--chunks`
- `--output`
- `--embedding-model`
- `--top-k`
- `--seed`
- `--limit`

## Error Handling

The builder should fail fast for:

- dataset root not being a list
- chunk payload missing `chunks`
- zero usable answerable items
- zero exported chunks

The builder should skip individual bad items when possible rather than failing the whole run, but the summary should report skipped item counts.

## Testing

Unit tests should cover:

- unique gold chunk id collection
- stable split assignment per source item
- answerable-only filtering
- hard negative selection excluding gold chunks
- easy negative fallback when retrieval yields only gold chunks
- duplicate prevention across repeated evidence references

Tests should use a fake embedder object with deterministic vectors or rankings so they do not require downloading a real model.

## Documentation

Update `README.md` with:

- a short description of the embedding dataset builder
- an example export-chunks command
- an example build command
- a note that the workflow is designed for English documents and English queries

## Constraints And Notes

- The implementation should stay ASCII-only unless existing file content requires otherwise.
- The project directory is currently not a Git repository in this environment, so the spec cannot be committed here.
- The first version should optimize for correctness and inspectability, not maximum speed.

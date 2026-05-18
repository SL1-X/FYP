# Build Eval Annotation Draft Design

## Goal

Add a lightweight workflow for creating human-annotation drafts in the same overall shape as the existing evaluation datasets.

The workflow should help the user start from a knowledge base that already contains English documents and produce a draft JSON file that can be manually completed into a proper eval dataset for:

- English document question answering
- embedding triplet generation
- retrieval evaluation

## Scope

This design covers:

- a script that samples representative content from a knowledge base
- a draft output format that stays close to the current eval dataset schema
- a short annotation guide for filling in the draft

This design does not cover:

- automatic question generation
- automatic gold evidence labeling
- automatic answer writing
- direct triplet construction from unlabeled documents

## Why This Exists

The current project can already:

- export chunks from a knowledge base
- build embedding triplets from an eval dataset
- clean triplets
- train a local embedding model

What is missing is the step between “new English documents were uploaded” and “we have a usable eval dataset with English questions and gold evidence”.

The user now has a larger English knowledge base under:

- `6e149b78cd22477ead4b1661032c364f`

That knowledge base is already chunked and stored in the vector database, but there is no labeled eval dataset for it yet.

## Recommended Approach

Use a doc-first draft builder.

The script should:

- inspect chunks that already exist for the target knowledge base
- group them by document
- choose a small number of representative chunks per document
- emit draft eval items in a schema that mirrors the current eval dataset structure

Why this approach:

- it fits the current manual labeling workflow
- it keeps the output compatible with existing downstream scripts
- it avoids low-quality auto-generated questions that could poison the embedding dataset later

## Output Format

The output should be a JSON array, matching the current eval dataset style as closely as possible.

Each draft item should contain:

- `id`
- `category`
- `question`
- `answerability`
- `expected_claims`
- `ideal_answer`

### Draft Field Rules

#### `id`

The script should generate stable placeholder IDs such as:

- `KB6E-D001-Q01`
- `KB6E-D001-Q02`

The exact prefix can be derived from the target knowledge base.

#### `category`

Default to:

- `factual`

The annotator can later change this if needed.

#### `question`

Default to an empty string.

This is intentionally left blank for the human annotator to write a real English user-style question.

#### `answerability`

Default to:

- `answerable`

The annotator may later change this if the intended question should be unanswerable.

#### `expected_claims`

Pre-populate one draft claim object so the structure is ready for annotation.

The first version should emit:

- `claim_id`
- `claim`
- `importance`
- `gold_evidence`

Defaults:

- `claim` = empty string
- `importance` = `core`
- `gold_evidence` = a list containing one candidate evidence entry built from the selected chunk

Each candidate evidence entry should include:

- `doc_id`
- `doc_name`
- `chunk_id`
- `evidence_text`

The `evidence_text` should contain the selected chunk text so the annotator can judge whether it supports the question they will write.

#### `ideal_answer`

Default to an empty string.

This is also left for the human annotator.

## Sampling Strategy

The workflow is document-first, not chunk-first.

### Document Selection

The script should operate over chunks from one target knowledge base and group them by `doc_id`.

By default, it should include all available documents unless the user sets a limit.

### Chunk Selection

For each selected document, the script should choose representative candidate chunks.

The first version should stay simple and deterministic:

- prefer chunks with non-empty content
- prefer `child` chunks over `parent` chunks when both exist
- filter out very short chunks
- keep original document order when possible
- take the first N usable representative chunks per document

This is intentionally conservative. The goal is to reduce annotation friction, not to optimize sample diversity perfectly in v1.

## CLI Design

Add:

- `scripts/build_eval_annotation_draft.py`

Planned arguments:

- `--kb-id`
- `--output`
- `--doc-limit`
- `--questions-per-doc`
- `--min-chars`
- `--include-content-preview`

### Argument Behavior

- `--kb-id`: target knowledge base ID
- `--output`: path to the draft JSON file
- `--doc-limit`: optional cap on number of documents
- `--questions-per-doc`: number of draft questions to create per document
- `--min-chars`: minimum chunk content length for a chunk to be considered usable
- `--include-content-preview`: optional preview length to include in auxiliary metadata if helpful

The script may also emit a compact JSON summary to stdout, similar to the other repo scripts.

## Annotation Guide

Add a short guide document that explains how to turn the draft into a high-quality English eval dataset.

Suggested path:

- `docs/annotation_guide_eval_draft.md`

The guide should explain:

- write natural English user questions, not section-title restatements
- keep questions answerable from the cited evidence
- keep `gold_evidence` limited to truly supporting chunks
- write concise English `claim` and `ideal_answer`
- avoid overly broad or multi-hop questions in the first labeling pass

## Error Handling

Fail fast for:

- missing knowledge base collection
- no usable chunks found
- invalid output path parent creation failure

Do not fail just because:

- some documents only contain unusable chunks

Those documents can be skipped and counted in the summary.

## Testing

Unit tests should cover:

- grouping chunks by document
- selecting representative usable chunks
- emitting draft items in the expected eval-like schema
- stable ID generation
- skipping unusable documents
- CLI help behavior

Tests should use tiny fake chunk payloads and should not require a live Chroma database.

## Documentation

Update `README.md` with a short section describing:

- why this draft builder exists
- that it is intended for English documents and English questions
- how the draft connects to the later triplet workflow

## Constraints And Notes

- Keep the first version simple and deterministic.
- The output should be easy to edit manually.
- Downstream compatibility matters more than fancy automation.
- The workflow is a labeling bootstrap tool, not a replacement for human annotation.

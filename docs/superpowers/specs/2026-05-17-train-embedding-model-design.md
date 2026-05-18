# Train Embedding Model Design

## Goal

Add a local training workflow for a SentenceTransformer dual-encoder embedding model using the cleaned English triplet dataset.

The workflow should:

- train on `query / positive / negative` triplets
- save a local embedding model directory
- report simple train/validation/test metrics

The target use case is English document question answering over English source documents.

## Scope

This design covers:

- a local embedding training CLI
- triplet dataset loading and split handling
- lightweight validation metrics
- unit tests for data loading and CLI behavior
- README usage documentation

This design does not cover:

- remote API fine-tuning
- automatic integration into online serving
- full retrieval benchmark automation

## Inputs

The trainer will consume a cleaned triplet JSONL dataset with rows containing:

- `query`
- `positive`
- `negative`
- `split`

Expected dataset path for the first run:

- `exports/embedding_triplets_ca942_clean.jsonl`

## Output

The workflow will produce:

- a local SentenceTransformer model directory
- a JSON training summary printed to stdout

The summary should include:

- `dataset`
- `output_dir`
- `model_name`
- `epochs`
- `batch_size`
- `learning_rate`
- `train_examples`
- `val_examples`
- `test_examples`
- `train_loss_by_epoch`
- validation/test metrics when those splits exist

## Recommended Approach

Train a local SentenceTransformer using triplet-style supervision and evaluate with a simple similarity ranking metric.

Why this approach:

- it matches the cleaned dataset already produced in this repo
- it keeps the workflow local and easy to iterate on
- it gives a lightweight signal before running larger retrieval evaluations

## Training Strategy

### Base model

Use a SentenceTransformer model name or local path, defaulting to:

- `sentence-transformers/all-MiniLM-L6-v2`

### Objective

Use standard triplet supervision for dual-encoder training.

The first version may use a built-in sentence-transformers loss suitable for triplets, such as:

- `TripletLoss`
- or another minimal triplet-compatible ranking loss

The implementation should stay conservative and easy to inspect.

### Split handling

Read rows by their `split` field:

- `train`
- `val`
- `test`

Training requires at least one `train` row.

### Lightweight evaluation

For each validation/test row:

- encode query, positive, negative
- compute cosine similarity
- count a success when `sim(query, positive) > sim(query, negative)`

Report at least:

- `pairwise_accuracy`
- average positive similarity
- average negative similarity

This is not a full retrieval benchmark, but it is enough to confirm the model is learning the intended ranking direction.

## Components

### `scripts/train_embedding_model.py`

Add a CLI entrypoint that:

- loads the cleaned triplet dataset
- initializes a SentenceTransformer base model
- trains on `split=train`
- saves the trained model
- prints a JSON summary

Planned CLI arguments:

- `--dataset`
- `--output-dir`
- `--model-name`
- `--epochs`
- `--batch-size`
- `--learning-rate`

### Optional script-local helpers

The first version can keep helper logic in the script if it remains small and focused.

Helpers may include:

- dataset loading
- split filtering
- evaluation metric computation

## Error Handling

Fail fast for:

- missing dataset file
- malformed JSONL rows
- missing required triplet fields
- no `train` rows

Validation/test splits may be empty; in that case the summary should omit or null out those metrics rather than failing.

## Testing

Unit tests should cover:

- loading valid triplet rows
- rejecting malformed rows
- split filtering
- lightweight evaluation metric computation
- CLI help behavior

Tests should avoid downloading real models. Use tiny fake rows and isolate pure helper behavior where possible.

## Documentation

Update `README.md` with:

- an example training command using `exports/embedding_triplets_ca942_clean.jsonl`
- a note that the workflow is for English triplets and local SentenceTransformer training

## Constraints And Notes

- Keep the first version local and minimal.
- Prefer a simple, transparent training loop over a heavily abstracted setup.
- Use the cleaned triplet dataset for training, not the raw pre-cleaning dataset.

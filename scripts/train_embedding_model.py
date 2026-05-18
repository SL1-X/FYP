#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable


REQUIRED_FIELDS = ("query", "positive", "negative", "split")
KNOWN_SPLITS = ("train", "val", "test")
DEFAULT_LOSS_NAME = "MultipleNegativesRankingLoss"


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL row at line {line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at line {line_number}")
            records.append(record)
    return records


def validate_records(records: Iterable[dict[str, Any]]) -> None:
    for index, record in enumerate(records, start=1):
        for field in REQUIRED_FIELDS:
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Record {index} missing required field: {field}"
                )
        split = record["split"].strip()
        if split not in KNOWN_SPLITS:
            expected_splits = ", ".join(KNOWN_SPLITS)
            raise ValueError(
                f"Record {index} has invalid split '{split}'; expected one of: "
                f"{expected_splits}"
            )


def split_records(records: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped = {split: [] for split in KNOWN_SPLITS}
    for record in records:
        split = str(record.get("split") or "").strip()
        if split in grouped:
            grouped[split].append(record)
    return grouped


def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    left = [float(value) for value in a]
    right = [float(value) for value in b]
    if len(left) != len(right) or not left:
        return 0.0
    dot_product = sum(x * y for x, y in zip(left, right))
    left_norm = math.sqrt(sum(x * x for x in left))
    right_norm = math.sqrt(sum(y * y for y in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot_product / (left_norm * right_norm)


def compute_pairwise_metrics(
    similarities_or_model: Any,
    records: list[dict[str, Any]] | None = None,
    *,
    batch_size: int = 32,
) -> dict[str, float] | None:
    rows: list[dict[str, float]]
    if records is None:
        rows = list(similarities_or_model)
    else:
        model = similarities_or_model
        if not records:
            return None
        rows = []
        effective_batch_size = max(1, batch_size)
        for start_index in range(0, len(records), effective_batch_size):
            batch = records[start_index : start_index + effective_batch_size]
            queries = [record["query"] for record in batch]
            positives = [record["positive"] for record in batch]
            negatives = [record["negative"] for record in batch]
            query_embeddings = model.encode(queries, normalize_embeddings=True)
            positive_embeddings = model.encode(positives, normalize_embeddings=True)
            negative_embeddings = model.encode(negatives, normalize_embeddings=True)
            for index in range(len(batch)):
                rows.append(
                    {
                        "positive_similarity": cosine_similarity(
                            query_embeddings[index],
                            positive_embeddings[index],
                        ),
                        "negative_similarity": cosine_similarity(
                            query_embeddings[index],
                            negative_embeddings[index],
                        ),
                    }
                )

    if not rows:
        return None

    positive_total = 0.0
    negative_total = 0.0
    wins = 0
    for row in rows:
        positive_similarity = float(row["positive_similarity"])
        negative_similarity = float(row["negative_similarity"])
        positive_total += positive_similarity
        negative_total += negative_similarity
        if positive_similarity > negative_similarity:
            wins += 1

    count = len(rows)
    average_positive = positive_total / count
    average_negative = negative_total / count
    return {
        "pairwise_accuracy": wins / count,
        "average_positive_similarity": average_positive,
        "average_negative_similarity": average_negative,
        "avg_positive_similarity": average_positive,
        "avg_negative_similarity": average_negative,
    }


def load_sentence_transformer(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _move_features_to_device(features: dict[str, Any], device: Any) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in features.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _build_sentence_features(model: Any, texts: list[str]) -> dict[str, Any]:
    features = model.tokenize(texts)
    return _move_features_to_device(features, model.device)


def fit_sentence_transformer(
    model: Any,
    train_records: list[dict[str, Any]],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> list[float]:
    import torch
    from sentence_transformers import losses

    if not train_records:
        raise ValueError("Dataset must contain at least one train record")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than 0")

    loss_function = losses.MultipleNegativesRankingLoss(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_history: list[float] = []
    randomizer = random.Random(0)

    model.train()
    for _ in range(epochs):
        epoch_records = list(train_records)
        randomizer.shuffle(epoch_records)
        batch_losses: list[float] = []
        for start_index in range(0, len(epoch_records), batch_size):
            batch = epoch_records[start_index : start_index + batch_size]
            queries = [record["query"] for record in batch]
            positives = [record["positive"] for record in batch]
            negatives = [record["negative"] for record in batch]

            sentence_features = [
                _build_sentence_features(model, queries),
                _build_sentence_features(model, positives),
                _build_sentence_features(model, negatives),
            ]
            loss = loss_function(sentence_features, labels=None)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu().item()))

        epoch_loss = sum(batch_losses) / len(batch_losses)
        loss_history.append(round(epoch_loss, 6))

    model.eval()
    return loss_history


def build_summary(
    *,
    dataset: str,
    output_dir: str,
    model_name: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    epoch_losses: list[float],
    val_metrics: dict[str, Any] | None,
    test_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "dataset": dataset,
        "output_dir": output_dir,
        "model_name": model_name,
        "loss_name": DEFAULT_LOSS_NAME,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "test_examples": len(test_records),
        "train_loss_by_epoch": list(epoch_losses),
    }
    if val_metrics is not None:
        summary["val_metrics"] = val_metrics
    if test_metrics is not None:
        summary["test_metrics"] = test_metrics
    return summary


def run_training_workflow(
    *,
    dataset: str,
    output_dir: str,
    model_name: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    grouped_records: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    train_records = grouped_records["train"]
    val_records = grouped_records["val"]
    test_records = grouped_records["test"]
    if not train_records:
        raise ValueError("Dataset must contain at least one train record")

    model = load_sentence_transformer(model_name)
    epoch_losses = fit_sentence_transformer(
        model,
        train_records,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))

    val_metrics = compute_pairwise_metrics(model, val_records, batch_size=batch_size)
    test_metrics = compute_pairwise_metrics(model, test_records, batch_size=batch_size)
    return build_summary(
        dataset=dataset,
        output_dir=str(output_path),
        model_name=model_name,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        epoch_losses=epoch_losses,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a local embedding model with MultipleNegativesRankingLoss from triplet JSONL data",
    )
    parser.add_argument("--dataset", required=True, help="Path to triplet JSONL dataset")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the trained model artifacts will be saved",
    )
    parser.add_argument(
        "--model-name",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Base embedding model name or local path",
    )
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Optimizer learning rate",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    records = load_jsonl(args.dataset)
    validate_records(records)
    grouped_records = split_records(records)
    summary = run_training_workflow(
        dataset=args.dataset,
        output_dir=args.output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        grouped_records=grouped_records,
    )
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

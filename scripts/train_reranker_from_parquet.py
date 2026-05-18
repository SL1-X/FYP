#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from sentence_transformers.cross_encoder import CrossEncoder
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset


@dataclass
class PairRecord:
    query: str
    left: str
    right: str
    label: float
    split: str


class PairDataset(Dataset):
    def __init__(self, records: list[PairRecord]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> PairRecord:
        return self.records[index]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a reranker CrossEncoder from parquet shards with positive + hard-negative samples"
    )
    parser.add_argument("--parquet-glob", default="Reranker/*.parquet", help="Glob path for parquet shards")
    parser.add_argument("--output-dir", required=True, help="Directory to save trained reranker")
    parser.add_argument(
        "--model-name",
        default="BAAI/bge-reranker-v2-m3",
        help="Base HF model name or local path",
    )
    parser.add_argument("--sample-ratio", type=float, default=0.2, help="Query-level sample ratio in (0,1]")
    parser.add_argument(
        "--max-negatives-per-query",
        type=int,
        default=6,
        help="Keep top-K hard negatives per query (by neg score)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=0,
        help="Eval batch size; defaults to --batch-size when 0",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Accumulate gradients across this many micro-batches before optimizer step",
    )
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and run evaluation only (baseline mode)",
    )
    parser.add_argument(
        "--calibrate-threshold",
        action="store_true",
        help="Find best threshold on val split by F1 and report calibrated test metrics",
    )
    parser.add_argument(
        "--threshold-grid-size",
        type=int,
        default=99,
        help="Number of thresholds to scan between threshold-min and threshold-max",
    )
    parser.add_argument(
        "--threshold-min",
        type=float,
        default=0.01,
        help="Lower bound of threshold scan range",
    )
    parser.add_argument(
        "--threshold-max",
        type=float,
        default=0.99,
        help="Upper bound of threshold scan range",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Training device. auto prefers cuda > mps > cpu",
    )
    parser.add_argument(
        "--mps-empty-cache-interval",
        type=int,
        default=20,
        help="If device is mps, call torch.mps.empty_cache() every N optimizer steps (0 disables)",
    )
    return parser


def stable_hash_float(*parts: str) -> float:
    payload = "||".join(parts).encode("utf-8", errors="ignore")
    digest = hashlib.md5(payload).hexdigest()
    value = int(digest[:8], 16)
    return value / float(0xFFFFFFFF)


def assign_split(query: str, seed: int, val_ratio: float, test_ratio: float) -> str:
    r = stable_hash_float("split", str(seed), query)
    if r < test_ratio:
        return "test"
    if r < test_ratio + val_ratio:
        return "val"
    return "train"


def include_query(query: str, seed: int, sample_ratio: float) -> bool:
    if sample_ratio >= 1.0:
        return True
    return stable_hash_float("sample", str(seed), query) < sample_ratio


def ensure_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, tuple):
            return list(parsed)
    return []


def load_parquet(path: Path):
    try:
        import pandas as pd
    except Exception as exc:  # pragma: no cover - runtime guard
        raise RuntimeError(
            "Missing pandas. Install with: uv add pandas"
        ) from exc

    try:
        return pd.read_parquet(path)
    except Exception as exc:  # pragma: no cover - runtime guard
        raise RuntimeError(
            "Unable to read parquet. Install pyarrow first: uv add pyarrow"
        ) from exc


def build_records_from_shards(
    parquet_paths: list[Path],
    *,
    sample_ratio: float,
    max_negatives_per_query: int,
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> tuple[dict[str, list[PairRecord]], dict[str, Any]]:
    grouped: dict[str, list[PairRecord]] = {"train": [], "val": [], "test": []}
    stats = {
        "parquet_files": len(parquet_paths),
        "rows_seen": 0,
        "rows_sampled": 0,
        "pairs_written": 0,
        "pairs_positive": 0,
        "pairs_negative": 0,
        "queries_seen": 0,
        "queries_sampled": 0,
    }
    seen_queries: set[str] = set()
    sampled_queries: set[str] = set()

    for parquet_path in parquet_paths:
        df = load_parquet(parquet_path)
        required = {"query", "pos_text", "negs_text", "negs_score"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"{parquet_path} missing required columns: {sorted(missing)}")

        for row in df.itertuples(index=False):
            stats["rows_seen"] += 1
            query = str(getattr(row, "query", "") or "").strip()
            pos_text = str(getattr(row, "pos_text", "") or "").strip()
            if not query or not pos_text:
                continue

            seen_queries.add(query)
            if not include_query(query, seed, sample_ratio):
                continue

            stats["rows_sampled"] += 1
            sampled_queries.add(query)
            split = assign_split(query, seed, val_ratio, test_ratio)

            grouped[split].append(PairRecord(query=query, left=query, right=pos_text, label=1.0, split=split))
            stats["pairs_written"] += 1
            stats["pairs_positive"] += 1

            neg_texts = [str(x).strip() for x in ensure_list(getattr(row, "negs_text", [])) if str(x).strip()]
            neg_scores_raw = ensure_list(getattr(row, "negs_score", []))
            neg_scores: list[float] = []
            for score in neg_scores_raw:
                try:
                    neg_scores.append(float(score))
                except Exception:
                    neg_scores.append(0.0)

            if not neg_texts:
                continue

            if len(neg_scores) != len(neg_texts):
                if len(neg_scores) < len(neg_texts):
                    neg_scores.extend([0.0] * (len(neg_texts) - len(neg_scores)))
                else:
                    neg_scores = neg_scores[: len(neg_texts)]

            neg_pairs = list(zip(neg_texts, neg_scores))
            neg_pairs.sort(key=lambda item: item[1], reverse=True)
            if max_negatives_per_query > 0:
                neg_pairs = neg_pairs[:max_negatives_per_query]

            for neg_text, _ in neg_pairs:
                grouped[split].append(PairRecord(query=query, left=query, right=neg_text, label=0.0, split=split))
                stats["pairs_written"] += 1
                stats["pairs_negative"] += 1

    stats["queries_seen"] = len(seen_queries)
    stats["queries_sampled"] = len(sampled_queries)
    stats["train_pairs"] = len(grouped["train"])
    stats["val_pairs"] = len(grouped["val"])
    stats["test_pairs"] = len(grouped["test"])
    return grouped, stats


def build_collate_fn(model: CrossEncoder, max_length: int):
    def collate(records: list[PairRecord]) -> dict[str, Any]:
        encoded = model.tokenizer(
            [record.left for record in records],
            [record.right for record in records],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([record.label for record in records], dtype=torch.float32)
        encoded["queries"] = [record.query for record in records]
        return encoded

    return collate


def train_model(
    model: CrossEncoder,
    train_records: list[PairRecord],
    *,
    epochs: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    max_length: int,
    learning_rate: float,
    mps_empty_cache_interval: int,
) -> list[float]:
    train_loader = DataLoader(
        PairDataset(train_records),
        shuffle=True,
        batch_size=max(1, batch_size),
        collate_fn=build_collate_fn(model, max_length),
    )
    optimizer = AdamW(model.model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    device = next(model.model.parameters()).device
    epoch_losses: list[float] = []

    model.model.train()
    global_steps = 0
    for _ in range(max(1, epochs)):
        total_loss = 0.0
        batches = 0
        optimizer.zero_grad(set_to_none=True)
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch.pop("queries", None)
            features = {key: value.to(device) for key, value in batch.items()}
            outputs = model.model(**features)
            logits = outputs.logits.view(-1)
            raw_loss = loss_fn(logits, labels)
            loss = raw_loss / max(1, gradient_accumulation_steps)

            loss.backward()
            batches += 1
            should_step = (
                batches % max(1, gradient_accumulation_steps) == 0
                or batches == len(train_loader)
            )
            if should_step:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_steps += 1
                if (
                    device.type == "mps"
                    and mps_empty_cache_interval > 0
                    and global_steps % mps_empty_cache_interval == 0
                    and hasattr(torch, "mps")
                ):
                    torch.mps.empty_cache()

            total_loss += float(raw_loss.detach().cpu().item())

        epoch_losses.append(round(total_loss / max(1, batches), 6))

    model.model.eval()
    return epoch_losses


def binary_metrics(labels: list[int], probs: list[float], threshold: float = 0.5) -> dict[str, float]:
    preds = [1 if score >= threshold else 0 for score in probs]
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)

    total = max(1, len(labels))
    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def find_best_threshold_by_f1(
    labels: list[int],
    probs: list[float],
    *,
    min_threshold: float,
    max_threshold: float,
    grid_size: int,
) -> tuple[float, dict[str, float]]:
    if not labels or not probs or len(labels) != len(probs):
        return 0.5, binary_metrics(labels, probs, threshold=0.5)

    thresholds = np.linspace(min_threshold, max_threshold, num=max(2, grid_size))
    best_threshold = 0.5
    best_metrics = binary_metrics(labels, probs, threshold=0.5)
    best_f1 = float(best_metrics["f1"])

    for threshold in thresholds:
        metrics = binary_metrics(labels, probs, threshold=float(threshold))
        current_f1 = float(metrics["f1"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def mrr_at_k(labels_by_rank: list[int], k: int) -> float:
    for idx, label in enumerate(labels_by_rank[:k], start=1):
        if label > 0:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(labels_by_rank: list[int], k: int) -> float:
    ranked = labels_by_rank[:k]
    dcg = 0.0
    for i, rel in enumerate(ranked, start=1):
        dcg += (2**rel - 1) / math.log2(i + 1)
    ideal = sorted(labels_by_rank, reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal, start=1):
        idcg += (2**rel - 1) / math.log2(i + 1)
    return 0.0 if idcg == 0 else dcg / idcg


def ranking_metrics(records: list[PairRecord], probs: list[float], k: int = 10) -> dict[str, float]:
    by_query: dict[str, list[tuple[float, int]]] = {}
    for record, prob in zip(records, probs):
        by_query.setdefault(record.query, []).append((float(prob), int(record.label)))

    if not by_query:
        return {"queries": 0, "mrr@10": 0.0, "ndcg@10": 0.0}

    mrr_values: list[float] = []
    ndcg_values: list[float] = []
    for rows in by_query.values():
        ranked_labels = [label for _, label in sorted(rows, key=lambda item: item[0], reverse=True)]
        mrr_values.append(mrr_at_k(ranked_labels, k))
        ndcg_values.append(ndcg_at_k(ranked_labels, k))

    return {
        "queries": len(by_query),
        "mrr@10": round(sum(mrr_values) / len(mrr_values), 4),
        "ndcg@10": round(sum(ndcg_values) / len(ndcg_values), 4),
    }


def predict_probabilities(
    model: CrossEncoder,
    records: list[PairRecord],
    *,
    batch_size: int,
    max_length: int,
) -> list[float]:
    if not records:
        return []

    loader = DataLoader(
        PairDataset(records),
        shuffle=False,
        batch_size=max(1, batch_size),
        collate_fn=build_collate_fn(model, max_length),
    )
    device = next(model.model.parameters()).device
    probs: list[float] = []

    model.model.eval()
    with torch.no_grad():
        for batch in loader:
            batch.pop("labels", None)
            batch.pop("queries", None)
            features = {key: value.to(device) for key, value in batch.items()}
            logits = model.model(**features).logits.view(-1)
            batch_probs = torch.sigmoid(logits).detach().cpu().tolist()
            probs.extend(float(p) for p in batch_probs)

    return probs


def validate_args(args: argparse.Namespace) -> None:
    if not (0 < args.sample_ratio <= 1.0):
        raise ValueError("--sample-ratio must be in (0, 1]")
    if args.max_negatives_per_query < 1:
        raise ValueError("--max-negatives-per-query must be >= 1")
    if args.val_ratio < 0 or args.test_ratio < 0:
        raise ValueError("--val-ratio and --test-ratio must be >= 0")
    if args.val_ratio + args.test_ratio >= 1.0:
        raise ValueError("--val-ratio + --test-ratio must be < 1")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient-accumulation-steps must be >= 1")
    if args.eval_batch_size < 0:
        raise ValueError("--eval-batch-size must be >= 0")
    if args.mps_empty_cache_interval < 0:
        raise ValueError("--mps-empty-cache-interval must be >= 0")
    if args.threshold_grid_size < 2:
        raise ValueError("--threshold-grid-size must be >= 2")
    if not (0.0 <= args.threshold_min < args.threshold_max <= 1.0):
        raise ValueError("--threshold-min and --threshold-max must satisfy 0<=min<max<=1")


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device_arg


def main() -> int:
    args = build_parser().parse_args()
    validate_args(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    parquet_paths = sorted(Path().glob(args.parquet_glob))
    if not parquet_paths:
        raise SystemExit(f"No parquet files matched: {args.parquet_glob}")

    grouped_records, data_stats = build_records_from_shards(
        parquet_paths,
        sample_ratio=args.sample_ratio,
        max_negatives_per_query=args.max_negatives_per_query,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )

    train_records = grouped_records["train"]
    val_records = grouped_records["val"]
    test_records = grouped_records["test"]

    if not train_records and not args.eval_only:
        raise SystemExit("No training records after sampling/filtering. Increase --sample-ratio.")

    device = resolve_device(args.device)
    model = CrossEncoder(
        args.model_name,
        num_labels=1,
        max_length=args.max_length,
        device=device,
    )
    model.config.num_labels = 1

    epoch_losses: list[float] = []
    if not args.eval_only:
        try:
            epoch_losses = train_model(
                model,
                train_records,
                epochs=max(1, args.epochs),
                batch_size=args.batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                max_length=args.max_length,
                learning_rate=args.learning_rate,
                mps_empty_cache_interval=args.mps_empty_cache_interval,
            )
        except RuntimeError as exc:
            message = str(exc).lower()
            if "out of memory" in message:
                raise RuntimeError(
                    "Out-of-memory during training. Try smaller --batch-size (e.g. 1-2), "
                    "smaller --max-length (e.g. 256-384), lower --max-negatives-per-query (e.g. 2-4), "
                    "or force --device cpu."
                ) from exc
            raise

    output_dir = Path(args.output_dir)
    if not args.eval_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(output_dir))

    summary: dict[str, Any] = {
        "parquet_glob": args.parquet_glob,
        "output_dir": str(output_dir),
        "model_name": args.model_name,
        "sample_ratio": args.sample_ratio,
        "max_negatives_per_query": args.max_negatives_per_query,
        "seed": args.seed,
        "epochs": args.epochs,
        "eval_only": args.eval_only,
        "calibrate_threshold": args.calibrate_threshold,
        "device": device,
        "batch_size": args.batch_size,
        "eval_batch_size": (args.eval_batch_size or args.batch_size),
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "dataset_stats": data_stats,
        "train_loss_by_epoch": epoch_losses,
    }

    split_probs: dict[str, list[float]] = {}
    split_labels: dict[str, list[int]] = {}

    for split_name, split_records in [("val", val_records), ("test", test_records)]:
        if not split_records:
            continue
        probs = predict_probabilities(
            model,
            split_records,
            batch_size=(args.eval_batch_size or args.batch_size),
            max_length=args.max_length,
        )
        labels = [int(r.label) for r in split_records]
        split_probs[split_name] = probs
        split_labels[split_name] = labels
        summary[f"{split_name}_binary_metrics"] = binary_metrics(labels, probs)
        summary[f"{split_name}_ranking_metrics"] = ranking_metrics(split_records, probs, k=10)

    if args.calibrate_threshold and "val" in split_probs:
        best_threshold, best_val_metrics = find_best_threshold_by_f1(
            split_labels["val"],
            split_probs["val"],
            min_threshold=args.threshold_min,
            max_threshold=args.threshold_max,
            grid_size=args.threshold_grid_size,
        )
        summary["threshold_calibration"] = {
            "method": "maximize_val_f1",
            "threshold_min": args.threshold_min,
            "threshold_max": args.threshold_max,
            "threshold_grid_size": args.threshold_grid_size,
            "best_threshold": round(float(best_threshold), 4),
            "val_binary_metrics_at_best_threshold": best_val_metrics,
        }
        if "test" in split_probs:
            summary["test_binary_metrics_at_calibrated_threshold"] = binary_metrics(
                split_labels["test"],
                split_probs["test"],
                threshold=float(best_threshold),
            )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

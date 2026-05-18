#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class Record:
    run_name: str
    summary_file: str
    dataset: str
    output_dir: str
    model_name: str
    epochs: int
    batch_size: int
    learning_rate: float
    train_examples: int
    val_examples: int
    test_examples: int
    train_loss_last_epoch: float | None
    val_pairwise_accuracy: float | None
    test_pairwise_accuracy: float | None
    val_avg_positive_similarity: float | None
    val_avg_negative_similarity: float | None
    test_avg_positive_similarity: float | None
    test_avg_negative_similarity: float | None


def _safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _stage_from_dataset(dataset_path: str) -> str:
    name = Path(dataset_path).stem
    if name.startswith("embedding_triplets_"):
        return name.replace("embedding_triplets_", "", 1)
    return name


def load_records(pattern: str) -> list[Record]:
    records: list[Record] = []
    for summary_file in sorted(glob.glob(pattern)):
        path = Path(summary_file)
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        payload = json.loads(text)
        if not isinstance(payload, dict):
            continue

        train_loss_by_epoch = payload.get("train_loss_by_epoch") or []
        last_loss = None
        if isinstance(train_loss_by_epoch, list) and train_loss_by_epoch:
            last_loss = _safe_float(train_loss_by_epoch[-1])

        val_metrics = payload.get("val_metrics") if isinstance(payload.get("val_metrics"), dict) else {}
        test_metrics = payload.get("test_metrics") if isinstance(payload.get("test_metrics"), dict) else {}
        dataset = str(payload.get("dataset") or "")

        records.append(
            Record(
                run_name=_stage_from_dataset(dataset),
                summary_file=str(path),
                dataset=dataset,
                output_dir=str(payload.get("output_dir") or ""),
                model_name=str(payload.get("model_name") or ""),
                epochs=_safe_int(payload.get("epochs")),
                batch_size=_safe_int(payload.get("batch_size")),
                learning_rate=_safe_float(payload.get("learning_rate")) or 0.0,
                train_examples=_safe_int(payload.get("train_examples")),
                val_examples=_safe_int(payload.get("val_examples")),
                test_examples=_safe_int(payload.get("test_examples")),
                train_loss_last_epoch=last_loss,
                val_pairwise_accuracy=_safe_float(val_metrics.get("pairwise_accuracy")),
                test_pairwise_accuracy=_safe_float(test_metrics.get("pairwise_accuracy")),
                val_avg_positive_similarity=_safe_float(val_metrics.get("average_positive_similarity")),
                val_avg_negative_similarity=_safe_float(val_metrics.get("average_negative_similarity")),
                test_avg_positive_similarity=_safe_float(test_metrics.get("average_positive_similarity")),
                test_avg_negative_similarity=_safe_float(test_metrics.get("average_negative_similarity")),
            )
        )
    return records


def write_csv(records: list[Record], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "run_name",
        "summary_file",
        "dataset",
        "output_dir",
        "model_name",
        "epochs",
        "batch_size",
        "learning_rate",
        "train_examples",
        "val_examples",
        "test_examples",
        "train_loss_last_epoch",
        "val_pairwise_accuracy",
        "test_pairwise_accuracy",
        "val_avg_positive_similarity",
        "val_avg_negative_similarity",
        "test_avg_positive_similarity",
        "test_avg_negative_similarity",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in records:
            writer.writerow(r.__dict__)


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def write_markdown(records: list[Record], md_path: Path, csv_path: Path) -> None:
    md_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = []
    lines.append("# Embedding Training History")
    lines.append("")
    lines.append(f"- Last updated: `{now}`")
    lines.append(f"- Source logs pattern: `logs/train_embedding_from_parquet_*_summary.json`")
    lines.append(f"- Machine-readable CSV: `{csv_path.as_posix()}`")
    lines.append("")
    lines.append("| Run | Train/Val/Test | Epoch | Batch | LR | Train Loss (Last) | Val Acc | Test Acc |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in records:
        lines.append(
            f"| {r.run_name} | {r.train_examples}/{r.val_examples}/{r.test_examples} | "
            f"{r.epochs} | {r.batch_size} | {r.learning_rate:g} | "
            f"{_fmt(r.train_loss_last_epoch, 6)} | {_fmt(r.val_pairwise_accuracy)} | {_fmt(r.test_pairwise_accuracy)} |"
        )

    lines.append("")
    lines.append("## Similarity Breakdown")
    lines.append("")
    lines.append("| Run | Val Pos Sim | Val Neg Sim | Test Pos Sim | Test Neg Sim |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in records:
        lines.append(
            f"| {r.run_name} | {_fmt(r.val_avg_positive_similarity)} | {_fmt(r.val_avg_negative_similarity)} | "
            f"{_fmt(r.test_avg_positive_similarity)} | {_fmt(r.test_avg_negative_similarity)} |"
        )

    lines.append("")
    lines.append("## Source Files")
    lines.append("")
    for r in records:
        lines.append(f"- `{r.run_name}` -> `{r.summary_file}`")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate embedding training summaries into markdown and csv history."
    )
    parser.add_argument(
        "--pattern",
        default="logs/train_embedding_from_parquet_*_summary.json",
        help="Glob pattern for summary json files.",
    )
    parser.add_argument(
        "--markdown",
        default="docs/embedding_training_history.md",
        help="Output markdown path.",
    )
    parser.add_argument(
        "--csv",
        default="exports/embedding_training_history.csv",
        help="Output csv path.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    records = load_records(args.pattern)
    if not records:
        raise ValueError(f"No summary files found for pattern: {args.pattern}")
    records.sort(key=lambda item: item.run_name)
    md_path = Path(args.markdown)
    csv_path = Path(args.csv)
    write_csv(records, csv_path)
    write_markdown(records, md_path, csv_path)
    print(
        json.dumps(
            {
                "records": len(records),
                "markdown": str(md_path),
                "csv": str(csv_path),
                "pattern": args.pattern,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


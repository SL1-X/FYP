#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from sentence_transformers.cross_encoder import CrossEncoder
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset


def load_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a CrossEncoder judge model from synthesized examples")
    parser.add_argument("--dataset", required=True, help="JSONL dataset built by build_judge_train_dataset.py")
    parser.add_argument("--output-dir", required=True, help="Directory to save the trained model")
    parser.add_argument(
        "--model-name",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Base HF model name or local path",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    return parser


class PairDataset(Dataset):
    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return self.records[index]


def build_collate_fn(model: CrossEncoder, max_length: int):
    def collate(records: list[dict]) -> dict[str, torch.Tensor]:
        left_texts = [record["cross_encoder_left"] for record in records]
        right_texts = [record["cross_encoder_right"] for record in records]
        encoded = model.tokenizer(
            left_texts,
            right_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(
            [float(record["label"]) for record in records],
            dtype=torch.float32,
        )
        return encoded

    return collate


def train_model(
    model: CrossEncoder,
    train_records: list[dict],
    *,
    epochs: int,
    batch_size: int,
    max_length: int,
    learning_rate: float,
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
    for _ in range(max(1, epochs)):
        total_loss = 0.0
        batches = 0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            features = {key: value.to(device) for key, value in batch.items()}
            outputs = model.model(**features)
            logits = outputs.logits.view(-1)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu().item())
            batches += 1

        epoch_losses.append(round(total_loss / max(1, batches), 6))

    model.model.eval()
    return epoch_losses


def binary_metrics(labels: list[int], scores: list[float], threshold: float = 0.5) -> dict[str, float]:
    preds = [1 if score >= threshold else 0 for score in scores]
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
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main() -> int:
    args = build_parser().parse_args()
    records = load_jsonl(args.dataset)
    train_records = [r for r in records if r.get("split") == "train"]
    val_records = [r for r in records if r.get("split") == "val"]
    test_records = [r for r in records if r.get("split") == "test"]

    if not train_records:
        raise SystemExit("No training records found in split=train.")

    model = CrossEncoder(
        args.model_name,
        num_labels=1,
        max_length=args.max_length,
    )
    model.config.num_labels = 1
    epoch_losses = train_model(
        model,
        train_records,
        epochs=max(1, args.epochs),
        batch_size=args.batch_size,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
    )
    model.save(args.output_dir)

    summary = {
        "dataset": args.dataset,
        "output_dir": args.output_dir,
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "test_examples": len(test_records),
        "train_loss_by_epoch": epoch_losses,
    }

    for split_name, split_records in [("val", val_records), ("test", test_records)]:
        if not split_records:
            continue
        pair_texts = [
            [record["cross_encoder_left"], record["cross_encoder_right"]]
            for record in split_records
        ]
        labels = [int(record["label"]) for record in split_records]
        scores = [float(score) for score in model.predict(pair_texts)]
        summary[f"{split_name}_metrics"] = binary_metrics(labels, scores)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

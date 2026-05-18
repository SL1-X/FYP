#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.training.judge_dataset import build_judge_examples, load_dataset, write_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build judge/evaluator training examples from eval dataset")
    parser.add_argument("--dataset", required=True, help="Path to eval dataset JSON")
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL path for synthesized judge training examples",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset = load_dataset(args.dataset)
    examples = build_judge_examples(dataset)
    write_jsonl(args.output, examples)

    split_counts = Counter(example["split"] for example in examples)
    label_counts = Counter(example["label"] for example in examples)
    type_counts = Counter(example["example_type"] for example in examples)
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "output": args.output,
                "items": len(dataset),
                "examples": len(examples),
                "splits": dict(split_counts),
                "labels": dict(label_counts),
                "example_types": dict(type_counts),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

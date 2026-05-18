#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create staged subset JSONL files from a triplet dataset."
    )
    parser.add_argument("--input", required=True, help="Input triplet JSONL path")
    parser.add_argument("--output-dir", required=True, help="Output directory for staged files")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["s1:5000:1000:1000", "s2:20000:2000:2000", "s3:50000:5000:5000"],
        help=(
            "Stage specs with format name:train_count:val_count:test_count. "
            "Example: s1:5000:1000:1000 s2:20000:2000:2000"
        ),
    )
    return parser


def parse_stage_spec(raw: str) -> tuple[str, int, int, int]:
    parts = raw.split(":")
    if len(parts) != 4:
        raise ValueError(f"Invalid stage spec: {raw}")
    name = parts[0].strip()
    train_count = int(parts[1])
    val_count = int(parts[2])
    test_count = int(parts[3])
    if not name:
        raise ValueError(f"Invalid stage name in spec: {raw}")
    if min(train_count, val_count, test_count) < 0:
        raise ValueError(f"Stage counts must be >= 0: {raw}")
    return name, train_count, val_count, test_count


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at line {line_no}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL line {line_no} is not an object")
            rows.append(row)
    return rows


def sample_group(
    group: list[dict],
    count: int,
    rng: random.Random,
) -> list[dict]:
    if count <= 0:
        return []
    if count >= len(group):
        return list(group)
    return rng.sample(group, count)


def main() -> int:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(input_path)
    by_split: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        split = str(row.get("split") or "").strip()
        by_split[split].append(row)

    for split_name in ("train", "val", "test"):
        if split_name not in by_split or not by_split[split_name]:
            raise ValueError(f"Input dataset missing split '{split_name}' or split is empty.")

    rng = random.Random(args.seed)
    train_rows = list(by_split["train"])
    val_rows = list(by_split["val"])
    test_rows = list(by_split["test"])
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    summaries: list[dict] = []
    for stage_raw in args.stages:
        name, train_count, val_count, test_count = parse_stage_spec(stage_raw)
        stage_rows = []
        stage_rows.extend(sample_group(train_rows, train_count, rng))
        stage_rows.extend(sample_group(val_rows, val_count, rng))
        stage_rows.extend(sample_group(test_rows, test_count, rng))
        rng.shuffle(stage_rows)

        stage_path = output_dir / f"embedding_triplets_{name}.jsonl"
        with stage_path.open("w", encoding="utf-8") as f:
            for row in stage_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        stage_split_counts = Counter(str(r.get("split") or "") for r in stage_rows)
        summaries.append(
            {
                "stage": name,
                "output": str(stage_path),
                "rows": len(stage_rows),
                "split_counts": dict(stage_split_counts),
            }
        )

    summary = {
        "input": str(input_path),
        "input_rows": len(rows),
        "input_split_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "stages": summaries,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


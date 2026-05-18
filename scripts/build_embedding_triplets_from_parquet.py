#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

KNOWN_SPLITS = ("train", "val", "test")
DEFAULT_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a query/answer parquet dataset to embedding triplet JSONL."
    )
    parser.add_argument(
        "--input-parquet",
        required=True,
        help="Path to parquet file with 'query' and 'answer' columns.",
    )
    parser.add_argument("--output-jsonl", required=True, help="Output triplet JSONL path.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split assignment and random negatives.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation split ratio (0-1).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Test split ratio (0-1).",
    )
    parser.add_argument(
        "--min-answer-words",
        type=int,
        default=8,
        help="Drop rows with answer shorter than this token count after cleaning.",
    )
    parser.add_argument(
        "--max-answer-words",
        type=int,
        default=220,
        help="Truncate answer to this token count after cleaning.",
    )
    parser.add_argument(
        "--max-token-docfreq-ratio",
        type=float,
        default=0.1,
        help="Ignore query tokens appearing in more than this ratio of rows when mining hard negatives.",
    )
    parser.add_argument(
        "--min-overlap",
        type=int,
        default=1,
        help="Minimum token overlap to treat a mined negative as hard.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="If > 0, only keep first N usable rows after cleaning.",
    )
    return parser


def normalize_text(text: str) -> str:
    value = str(text or "")
    # Remove citation markers common in wiki exports.
    value = re.sub(r"\[[0-9]+\]", " ", value)
    # Normalize whitespace.
    value = re.sub(r"\s+", " ", value).strip()
    return value


def truncate_words(text: str, max_words: int) -> str:
    if max_words <= 0:
        return text
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def tokenize_query(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if len(w) >= 3 and w not in DEFAULT_STOPWORDS]


def stable_split(source_item_id: str, *, seed: int, val_ratio: float, test_ratio: float) -> str:
    digest = hashlib.md5(f"{seed}:{source_item_id}".encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10_000
    val_boundary = int((1.0 - val_ratio - test_ratio) * 10_000)
    test_boundary = int((1.0 - test_ratio) * 10_000)
    if bucket < max(0, min(10_000, val_boundary)):
        return "train"
    if bucket < max(0, min(10_000, test_boundary)):
        return "val"
    return "test"


def choose_negative_index(
    index: int,
    *,
    query_tokens: list[list[str]],
    answers: list[str],
    postings: dict[str, list[int]],
    token_docfreq: dict[str, int],
    max_df: int,
    min_overlap: int,
    randomizer: random.Random,
) -> tuple[int, str]:
    own_tokens = query_tokens[index]
    if own_tokens:
        overlaps: Counter[int] = Counter()
        for token in own_tokens:
            if token_docfreq.get(token, 0) > max_df:
                continue
            for candidate in postings.get(token, []):
                if candidate == index:
                    continue
                overlaps[candidate] += 1
        if overlaps:
            positive_answer = answers[index]
            for best_idx, best_overlap in overlaps.most_common():
                if best_overlap < min_overlap:
                    break
                if answers[best_idx] == positive_answer:
                    continue
                return best_idx, "hard_lexical"

    pool_size = len(query_tokens)
    if pool_size <= 1:
        raise ValueError("Need at least two samples to build negatives.")
    candidate = index
    positive_answer = answers[index]
    max_trials = min(200, pool_size * 2)
    trials = 0
    while candidate == index or answers[candidate] == positive_answer:
        candidate = randomizer.randrange(pool_size)
        trials += 1
        if trials >= max_trials:
            break
    if candidate == index or answers[candidate] == positive_answer:
        for idx in range(pool_size):
            if idx != index and answers[idx] != positive_answer:
                return idx, "easy_random"
    return candidate, "easy_random"


def validate_args(args: argparse.Namespace) -> None:
    if not (0.0 <= args.val_ratio <= 1.0):
        raise ValueError("--val-ratio must be between 0 and 1")
    if not (0.0 <= args.test_ratio <= 1.0):
        raise ValueError("--test-ratio must be between 0 and 1")
    if args.val_ratio + args.test_ratio >= 1.0:
        raise ValueError("--val-ratio + --test-ratio must be < 1")
    if args.min_answer_words < 1:
        raise ValueError("--min-answer-words must be >= 1")
    if args.max_answer_words < args.min_answer_words:
        raise ValueError("--max-answer-words must be >= --min-answer-words")


def main() -> int:
    args = build_parser().parse_args()
    validate_args(args)

    input_path = Path(args.input_parquet)
    output_path = Path(args.output_jsonl)
    if not input_path.exists():
        raise FileNotFoundError(f"Input parquet not found: {input_path}")

    df = pd.read_parquet(input_path)
    required_columns = {"query", "answer"}
    if not required_columns.issubset(set(df.columns)):
        raise ValueError("Input parquet must contain 'query' and 'answer' columns.")

    rows: list[tuple[str, str]] = []
    dropped_short_answer = 0
    for _, row in df.iterrows():
        query = normalize_text(row.get("query"))
        answer = normalize_text(row.get("answer"))
        if not query or not answer:
            continue
        answer = truncate_words(answer, args.max_answer_words)
        if len(answer.split()) < args.min_answer_words:
            dropped_short_answer += 1
            continue
        rows.append((query, answer))

    # De-duplicate on query/answer pairs while preserving order.
    deduped_rows = list(dict.fromkeys(rows))
    if args.limit and args.limit > 0:
        deduped_rows = deduped_rows[: args.limit]
    if len(deduped_rows) < 2:
        raise ValueError("Need at least two usable rows after cleaning.")

    queries = [q for q, _ in deduped_rows]
    answers = [a for _, a in deduped_rows]
    query_tokens = [tokenize_query(q) for q in queries]

    postings: dict[str, list[int]] = defaultdict(list)
    token_docfreq: dict[str, int] = Counter()
    for idx, tokens in enumerate(query_tokens):
        unique_tokens = set(tokens)
        for token in unique_tokens:
            postings[token].append(idx)
            token_docfreq[token] += 1

    max_df = max(1, int(args.max_token_docfreq_ratio * len(queries)))
    randomizer = random.Random(args.seed)

    records: list[dict[str, str]] = []
    negative_type_counts: Counter[str] = Counter()
    for idx, (query, positive) in enumerate(deduped_rows):
        source_item_id = f"parquet-{idx:06d}"
        split = stable_split(
            source_item_id,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
        )
        if split not in KNOWN_SPLITS:
            raise ValueError(f"Unexpected split: {split}")

        negative_index, negative_type = choose_negative_index(
            idx,
            query_tokens=query_tokens,
            answers=answers,
            postings=postings,
            token_docfreq=token_docfreq,
            max_df=max_df,
            min_overlap=args.min_overlap,
            randomizer=randomizer,
        )
        negative = answers[negative_index]

        records.append(
            {
                "id": f"{source_item_id}:{negative_index:06d}",
                "source_item_id": source_item_id,
                "split": split,
                "query": query,
                "positive": positive,
                "negative": negative,
                "negative_type": negative_type,
            }
        )
        negative_type_counts[negative_type] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    split_counts = Counter(r["split"] for r in records)
    summary = {
        "input_parquet": str(input_path),
        "output_jsonl": str(output_path),
        "total_input_rows": int(len(df)),
        "usable_rows_after_cleaning": len(rows),
        "usable_rows_after_dedup_limit": len(deduped_rows),
        "dropped_short_answer_rows": dropped_short_answer,
        "examples_written": len(records),
        "split_counts": dict(split_counts),
        "negative_type_counts": dict(negative_type_counts),
        "max_token_docfreq": max_df,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

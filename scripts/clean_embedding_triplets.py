#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"\w+")
SCALAR_FIELD_TYPES = (str, int, float, bool)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSONL at line {line_number} in {input_path}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_number} in {input_path}"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"Input dataset is empty: {input_path}")
    return rows


def token_count(text: str) -> int:
    return len(TOKEN_RE.findall(text or ""))


def normalize_row_field(row: dict[str, Any], field_name: str) -> str:
    value = row.get(field_name)
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, SCALAR_FIELD_TYPES):
        return str(value)
    raise ValueError(f"Row field {field_name!r} must be a scalar value or null")


def is_fragment_negative(text: str) -> bool:
    normalized = " ".join((text or "").split())
    if not normalized:
        return True

    tokens = TOKEN_RE.findall(normalized)
    if normalized.endswith(":"):
        return True

    alpha_tokens = [token for token in tokens if any(char.isalpha() for char in token)]
    if alpha_tokens:
        title_like = sum(token[:1].isupper() for token in alpha_tokens)
        lower_like = sum(token[:1].islower() for token in alpha_tokens)
        if title_like >= 3 and lower_like == 0:
            return True

    non_alnum_chars = sum(not char.isalnum() and char != "_" and not char.isspace() for char in normalized)
    if non_alnum_chars >= max(3, len(normalized) // 8):
        return True

    return False


def clean_rows(
    rows: list[dict[str, Any]],
    *,
    min_negative_tokens: int = 10,
    max_negative_reuse: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kept_rows: list[dict[str, Any]] = []
    negative_counts: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()
    dropped_examples: list[dict[str, str]] = []

    for row in rows:
        negative = normalize_row_field(row, "negative")
        negative_chunk_id = normalize_row_field(row, "negative_chunk_id")
        reason = ""

        if is_fragment_negative(negative):
            reason = "fragment_negative"
        elif token_count(negative) < min_negative_tokens:
            reason = "short_negative"
        elif negative_chunk_id and negative_counts[negative_chunk_id] >= max_negative_reuse:
            reason = "negative_reuse_cap"

        if reason:
            drop_reasons[reason] += 1
            dropped_examples.append(
                {
                    "id": str(row.get("id") or ""),
                    "reason": reason,
                    "negative_chunk_id": negative_chunk_id,
                }
            )
            continue

        kept_rows.append(row)
        if negative_chunk_id:
            negative_counts[negative_chunk_id] += 1

    report = {
        "total_rows": len(rows),
        "kept_rows": len(kept_rows),
        "dropped_rows": len(rows) - len(kept_rows),
        "drop_reasons": dict(drop_reasons),
        "dropped_examples": dropped_examples,
    }
    return kept_rows, report


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True))
            handle.write("\n")


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
        handle.write("\n")


def build_report(
    *,
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    kept_rows: list[dict[str, Any]],
    report: dict[str, Any],
) -> dict[str, Any]:
    full_report = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "report_path": str(report_path),
        "total_rows": report["total_rows"],
        "kept_rows": len(kept_rows),
        "dropped_rows": report["total_rows"] - len(kept_rows),
        "drop_reasons": report["drop_reasons"],
        "dropped_examples": report["dropped_examples"],
    }
    return full_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean embedding triplets with conservative rule-based filtering",
    )
    parser.add_argument("--input", required=True, help="Input JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--report", required=True, help="Output report JSON path")
    parser.add_argument(
        "--min-negative-tokens",
        type=int,
        default=10,
        help="Minimum token count required for negative passages",
    )
    parser.add_argument(
        "--max-negative-reuse",
        type=int,
        default=3,
        help="Maximum times a negative_chunk_id may be kept",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    rows = load_jsonl(args.input)
    kept_rows, report = clean_rows(
        rows,
        min_negative_tokens=args.min_negative_tokens,
        max_negative_reuse=args.max_negative_reuse,
    )
    full_report = build_report(
        input_path=args.input,
        output_path=args.output,
        report_path=args.report,
        kept_rows=kept_rows,
        report=report,
    )
    write_jsonl(args.output, kept_rows)
    write_json(args.report, full_report)
    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "report": str(args.report),
                "kept_rows": full_report["kept_rows"],
                "dropped_rows": full_report["dropped_rows"],
            },
            ensure_ascii=True,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

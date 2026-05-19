from __future__ import annotations

import argparse
import json
from pathlib import Path


SENTENCE_ENDINGS = {".", "!", "?", "。", "！", "？"}


def _text_of(chunk: dict) -> str:
    return str(chunk.get("content") or chunk.get("text") or "").strip()


def evaluate(payload: dict) -> dict:
    chunks = payload.get("chunks", payload if isinstance(payload, list) else [])
    parents = {}
    children = []
    untitled = 0

    for chunk in chunks:
        metadata = chunk.get("metadata", {}) or {}
        level = str(chunk.get("chunk_level") or metadata.get("chunk_level") or "").lower()
        cid = str(chunk.get("id") or chunk.get("chunk_id") or metadata.get("id") or "").strip()
        if level == "parent" and cid:
            parents[cid] = _text_of(chunk)
        if level == "child":
            children.append(chunk)
        section_title = str(
            chunk.get("section_title") or metadata.get("section_title") or ""
        ).strip()
        if section_title in {"", "Untitled Section", "未命名章节"}:
            untitled += 1

    equal_count = 0
    boundary_pass = 0
    for child in children:
        metadata = child.get("metadata", {}) or {}
        parent_id = str(child.get("parent_chunk_id") or metadata.get("parent_chunk_id") or "").strip()
        child_text = _text_of(child)
        parent_text = parents.get(parent_id, "")
        if parent_text and child_text and child_text == parent_text:
            equal_count += 1
        if child_text and child_text[-1] in SENTENCE_ENDINGS:
            boundary_pass += 1

    child_total = len(children)
    return {
        "total_chunks": len(chunks),
        "total_children": child_total,
        "sentence_boundary_pass_rate": round(
            (boundary_pass / child_total) if child_total else 1.0,
            6,
        ),
        "untitled_ratio": round((untitled / len(chunks)) if chunks else 0.0, 6),
        "parent_child_equal_count": equal_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate chunk quality metrics from exported JSON.")
    parser.add_argument("--input", required=True, help="Path to chunk export JSON")
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text())
    summary = evaluate(payload)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

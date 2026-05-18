#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any


def load_items(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Expected a JSON array of draft items")
    return payload


def write_items(path: str | Path, items: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def normalize_text(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", str(text or "")).strip()
    collapsed = collapsed.replace("Abstract ", "")
    return collapsed.strip()


def document_label(item: dict[str, Any]) -> str:
    gold_evidence = (
        item.get("expected_claims", [{}])[0].get("gold_evidence", [{}])[0]
    )
    raw_name = str(gold_evidence.get("doc_name") or "").strip()
    if raw_name.lower().endswith(".pdf"):
        return raw_name[:-4]
    return raw_name or "this paper"


def build_question(item: dict[str, Any], normalized_evidence: str) -> str:
    label = document_label(item)
    item_id = str(item.get("id") or "")
    question_slot = 1
    match = re.search(r"-Q(\d+)$", item_id)
    if match:
        question_slot = int(match.group(1))

    lower_text = normalized_evidence.lower()
    if question_slot == 1:
        if "review" in lower_text or "survey" in lower_text:
            return f'What does "{label}" review or survey?'
        if "we propose" in lower_text or "we introduce" in lower_text or "this paper presents" in lower_text:
            return f'What is the main contribution of "{label}"?'
        return f'What is the main focus of "{label}"?'

    if "outperform" in lower_text or "improve" in lower_text or "achieves" in lower_text:
        return f'According to "{label}", what key result is described in this passage?'
    if "we propose" in lower_text or "we introduce" in lower_text:
        return f'According to "{label}", what method or approach is described in this passage?'
    return f'According to "{label}", what key claim or detail is described in this passage?'


def build_claim(evidence_text: str) -> str:
    text = normalize_text(evidence_text)
    if not text:
        return "The passage needs manual review before a precise claim can be written."

    sentence_match = re.search(r"(.{30,220}?[.!?])(?:\s|$)", text)
    if sentence_match:
        snippet = sentence_match.group(1).strip()
    else:
        words = text.split()
        snippet = " ".join(words[:24]).strip()

    snippet = snippet.strip(" .")
    if not snippet:
        return "The passage needs manual review before a precise claim can be written."

    if len(snippet.split()) > 24:
        snippet = " ".join(snippet.split()[:24]).strip(" ,.;:")
    return snippet


def build_ideal_answer(claim: str) -> str:
    claim = claim.strip()
    if not claim:
        return ""
    if claim.endswith("."):
        return claim
    return f"{claim}."


def classify_confidence(evidence_text: str) -> str:
    text = normalize_text(evidence_text)
    if not text:
        return "low"

    tokens = text.split()
    long_joined_tokens = sum(1 for token in tokens if len(token) >= 18)
    suspicious_tokens = sum(
        1
        for token in tokens
        if len(token) >= 14 and ("," in token or re.search(r"[a-z][A-Z]", token))
    )
    no_space_ratio = text.count(" ") / max(len(text), 1)
    lower_text = text.lower()

    if long_joined_tokens >= 3 or suspicious_tokens >= 1 or no_space_ratio < 0.11:
        return "low"
    if any(
        phrase in lower_text
        for phrase in ("abstract", "we propose", "we introduce", "we show", "this paper")
    ):
        return "high"
    return "medium"


def autofill_item(item: dict[str, Any]) -> dict[str, Any]:
    filled = copy.deepcopy(item)
    first_claim = filled.get("expected_claims", [{}])[0]
    first_evidence = first_claim.get("gold_evidence", [{}])[0]
    evidence_text = str(first_evidence.get("evidence_text") or "")
    normalized_evidence = normalize_text(evidence_text)
    claim = build_claim(evidence_text)

    filled["question"] = build_question(filled, normalized_evidence)
    first_claim["claim"] = claim
    filled["ideal_answer"] = build_ideal_answer(claim)

    draft_metadata = dict(filled.get("_draft_metadata") or {})
    draft_metadata["auto_fill_confidence"] = classify_confidence(evidence_text)
    draft_metadata["requires_review"] = True
    draft_metadata["auto_fill_method"] = "heuristic"
    filled["_draft_metadata"] = draft_metadata
    return filled


def build_summary(*, input_path: str, output_path: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    confidence_counts: dict[str, int] = {}
    for item in items:
        confidence = str((item.get("_draft_metadata") or {}).get("auto_fill_confidence") or "")
        if confidence:
            confidence_counts[confidence] = confidence_counts.get(confidence, 0) + 1
    return {
        "input": input_path,
        "output": output_path,
        "items": len(items),
        "confidence_counts": confidence_counts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autofill eval annotation drafts with English placeholders",
    )
    parser.add_argument("--input", required=True, help="Input draft JSON path")
    parser.add_argument("--output", required=True, help="Output autofilled JSON path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    items = load_items(args.input)
    filled_items = [autofill_item(item) for item in items]
    write_items(args.output, filled_items)
    print(
        json.dumps(
            build_summary(
                input_path=args.input,
                output_path=args.output,
                items=filled_items,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

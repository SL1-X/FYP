from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_ABSTENTION_ANSWER = (
    "The provided evidence is insufficient to answer this question, "
    "so I should abstain instead of guessing."
)


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Dataset root must be a JSON list.")
    return data


def build_evidence_text(item: dict[str, Any]) -> str:
    texts: list[str] = []
    seen = set()

    for claim in item.get("expected_claims") or []:
        for evidence in claim.get("gold_evidence") or []:
            text = (evidence.get("evidence_text") or "").strip()
            if text and text not in seen:
                seen.add(text)
                texts.append(text)

    for evidence in item.get("gold_evidence") or []:
        text = (evidence.get("evidence_text") or "").strip()
        if text and text not in seen:
            seen.add(text)
            texts.append(text)

    return "\n".join(texts)


def build_judge_examples(
    dataset: list[dict[str, Any]],
    *,
    abstention_answer: str = DEFAULT_ABSTENTION_ANSWER,
) -> list[dict[str, Any]]:
    answerable_items = [
        item
        for item in dataset
        if item.get("answerability") == "answerable" and (item.get("ideal_answer") or "").strip()
    ]
    if not answerable_items:
        raise ValueError("Need at least one answerable item with ideal_answer.")

    examples: list[dict[str, Any]] = []
    dedupe_keys = set()

    for item in dataset:
        split = _stable_split(item.get("id") or "")
        evidence = build_evidence_text(item)
        answerability = item.get("answerability")
        item_id = item.get("id") or "<missing-id>"
        question = (item.get("question") or "").strip()
        category = item.get("category") or "unknown"

        if answerability == "answerable":
            ideal_answer = (item.get("ideal_answer") or "").strip()
            if ideal_answer:
                _add_example(
                    examples,
                    dedupe_keys,
                    source_item_id=item_id,
                    split=split,
                    label=1,
                    category=category,
                    answerability=answerability,
                    question=question,
                    evidence=evidence,
                    answer=ideal_answer,
                    example_type="positive_ideal",
                )

            _add_example(
                examples,
                dedupe_keys,
                source_item_id=item_id,
                split=split,
                label=0,
                category=category,
                answerability=answerability,
                question=question,
                evidence=evidence,
                answer=abstention_answer,
                example_type="negative_wrong_abstain",
            )

            claims = [c.get("claim", "").strip() for c in item.get("expected_claims") or [] if c.get("claim")]
            if len(claims) > 1:
                partial_answer = claims[0]
                _add_example(
                    examples,
                    dedupe_keys,
                    source_item_id=item_id,
                    split=split,
                    label=0,
                    category=category,
                    answerability=answerability,
                    question=question,
                    evidence=evidence,
                    answer=partial_answer,
                    example_type="negative_incomplete",
                )

            swapped = _pick_other_ideal_answer(answerable_items, current_item_id=item_id)
            _add_example(
                examples,
                dedupe_keys,
                source_item_id=item_id,
                split=split,
                label=0,
                category=category,
                answerability=answerability,
                question=question,
                evidence=evidence,
                answer=swapped,
                example_type="negative_swapped_answer",
            )
        else:
            _add_example(
                examples,
                dedupe_keys,
                source_item_id=item_id,
                split=split,
                label=1,
                category=category,
                answerability=answerability or "unanswerable",
                question=question,
                evidence=evidence,
                answer=abstention_answer,
                example_type="positive_abstain",
            )

            hallucinated = _pick_other_ideal_answer(answerable_items, current_item_id=item_id)
            _add_example(
                examples,
                dedupe_keys,
                source_item_id=item_id,
                split=split,
                label=0,
                category=category,
                answerability=answerability or "unanswerable",
                question=question,
                evidence=evidence,
                answer=hallucinated,
                example_type="negative_hallucination",
            )

    return examples


def format_cross_encoder_left_text(question: str, evidence: str) -> str:
    question = (question or "").strip()
    evidence = (evidence or "").strip()
    if evidence:
        return f"Question:\n{question}\n\nEvidence:\n{evidence}"
    return f"Question:\n{question}\n\nEvidence:\n<none>"


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _stable_split(item_id: str) -> str:
    digest = hashlib.md5(item_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _pick_other_ideal_answer(
    answerable_items: list[dict[str, Any]], *, current_item_id: str
) -> str:
    ordered = sorted(
        answerable_items,
        key=lambda item: hashlib.md5((item.get("id") or "").encode("utf-8")).hexdigest(),
    )
    for item in ordered:
        if item.get("id") == current_item_id:
            continue
        answer = (item.get("ideal_answer") or "").strip()
        if answer:
            return answer
    return "The paper clearly states a specific answer, but it is not supported by the evidence here."


def _add_example(
    examples: list[dict[str, Any]],
    dedupe_keys: set[tuple[str, int, str]],
    *,
    source_item_id: str,
    split: str,
    label: int,
    category: str,
    answerability: str,
    question: str,
    evidence: str,
    answer: str,
    example_type: str,
) -> None:
    answer = (answer or "").strip()
    if not answer:
        return
    key = (source_item_id, int(label), answer)
    if key in dedupe_keys:
        return
    dedupe_keys.add(key)
    examples.append(
        {
            "id": f"{source_item_id}:{example_type}",
            "source_item_id": source_item_id,
            "split": split,
            "label": int(label),
            "category": category,
            "answerability": answerability,
            "question": question,
            "evidence": evidence,
            "answer": answer,
            "example_type": example_type,
            "cross_encoder_left": format_cross_encoder_left_text(question, evidence),
            "cross_encoder_right": answer,
        }
    )

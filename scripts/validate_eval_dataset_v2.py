#!/usr/bin/env python3
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_DATASET = "eval_dataset_v2.json"
DEFAULT_CHUNKS = "exports/chunks_aec382497b184202acf87360822804d9_full.json"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_text(text: str) -> str:
    text = (text or "").lower()
    text = text.replace("\u2010", "-").replace("\u2011", "-").replace("\u2013", "-")
    return "".join(re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", text))


def evidence_matches(evidence_text: str, chunk_content: str) -> bool:
    content_norm = normalize_text(chunk_content)
    segments = re.split(r"\.{3,}|\u2026", evidence_text or "")
    checked = 0
    for segment in segments:
        segment_norm = normalize_text(segment)
        if not segment_norm:
            continue
        checked += 1
        if segment_norm not in content_norm:
            return False
    return checked > 0


def iter_evidences(item: dict) -> list[tuple[str, dict]]:
    evidences = []
    for claim in item.get("expected_claims") or []:
        claim_id = claim.get("claim_id") or "<missing-claim-id>"
        for evidence in claim.get("gold_evidence") or []:
            evidences.append((claim_id, evidence))
    for evidence in item.get("gold_evidence") or []:
        evidences.append(("<item-level>", evidence))
    return evidences


def validate(dataset_path: Path, chunks_path: Path) -> int:
    dataset = load_json(dataset_path)
    chunk_payload = load_json(chunks_path)
    chunks = chunk_payload.get("chunks", chunk_payload if isinstance(chunk_payload, list) else [])
    chunk_map = {chunk.get("chunk_id") or chunk.get("id"): chunk for chunk in chunks}

    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(dataset, list):
        errors.append("Dataset root must be a JSON list.")
        dataset = []

    ids = [item.get("id") for item in dataset if isinstance(item, dict)]
    for item_id, count in Counter(ids).items():
        if not item_id:
            errors.append("Every item must have a non-empty id.")
        elif count > 1:
            errors.append(f"Duplicate item id: {item_id}")

    category_counts = Counter()
    answerability_counts = Counter()
    claim_count = 0
    evidence_count = 0

    for idx, item in enumerate(dataset, start=1):
        if not isinstance(item, dict):
            errors.append(f"Item #{idx} must be an object.")
            continue

        item_id = item.get("id", f"#{idx}")
        category_counts[item.get("category", "<missing>")] += 1
        answerability = item.get("answerability")
        answerability_counts[answerability or "<missing>"] += 1
        claims = item.get("expected_claims") or []

        if answerability not in {"answerable", "unanswerable"}:
            errors.append(f"{item_id}: answerability must be answerable or unanswerable.")

        if answerability == "answerable" and not claims:
            errors.append(f"{item_id}: answerable item must have expected_claims.")

        if answerability == "unanswerable":
            if claims:
                errors.append(f"{item_id}: unanswerable item should not have expected_claims.")
            if item.get("gold_evidence"):
                errors.append(f"{item_id}: unanswerable item should not have item-level gold_evidence.")
            if item.get("expected_behavior") != "abstain":
                warnings.append(f"{item_id}: unanswerable item should set expected_behavior to abstain.")

        seen_claim_ids = set()
        for claim in claims:
            claim_count += 1
            claim_id = claim.get("claim_id")
            if not claim_id:
                errors.append(f"{item_id}: claim is missing claim_id.")
            elif claim_id in seen_claim_ids:
                errors.append(f"{item_id}: duplicate claim_id {claim_id}.")
            seen_claim_ids.add(claim_id)

            if not claim.get("claim"):
                errors.append(f"{item_id}/{claim_id}: claim text is missing.")
            if claim.get("importance") not in {"core", "supporting"}:
                warnings.append(f"{item_id}/{claim_id}: importance should be core or supporting.")
            if answerability == "answerable" and not claim.get("gold_evidence"):
                errors.append(f"{item_id}/{claim_id}: answerable claim needs gold_evidence.")

        for claim_id, evidence in iter_evidences(item):
            evidence_count += 1
            chunk_id = evidence.get("chunk_id")
            if not chunk_id:
                errors.append(f"{item_id}/{claim_id}: evidence missing chunk_id.")
                continue
            chunk = chunk_map.get(chunk_id)
            if not chunk:
                errors.append(f"{item_id}/{claim_id}: chunk_id not found: {chunk_id}")
                continue
            if evidence.get("doc_id") and evidence.get("doc_id") != chunk.get("doc_id"):
                errors.append(
                    f"{item_id}/{claim_id}: doc_id mismatch for {chunk_id}: "
                    f"{evidence.get('doc_id')} != {chunk.get('doc_id')}"
                )
            if evidence.get("evidence_text") and not evidence_matches(
                evidence.get("evidence_text", ""), chunk.get("content", "")
            ):
                errors.append(f"{item_id}/{claim_id}: evidence_text not found in chunk {chunk_id}.")

    print(
        json.dumps(
            {
                "dataset": str(dataset_path),
                "chunks": str(chunks_path),
                "items": len(dataset),
                "claims": claim_count,
                "evidences": evidence_count,
                "categories": dict(category_counts),
                "answerability": dict(answerability_counts),
                "errors": errors,
                "warnings": warnings,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 1 if errors else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate eval_dataset_v2 evidence annotations")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    raise SystemExit(validate(Path(args.dataset), Path(args.chunks)))

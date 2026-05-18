from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    dataset_path = Path(path)
    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Dataset root must be a JSON list.")
    return data


def load_chunks(path: str | Path) -> list[dict[str, Any]]:
    chunks_path = Path(path)
    with chunks_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
        raise ValueError("Chunks payload must contain a 'chunks' list.")
    return payload["chunks"]


def collect_gold_chunk_ids(item: dict[str, Any]) -> list[str]:
    chunk_ids: list[str] = []
    seen: set[str] = set()

    for claim in item.get("expected_claims") or []:
        for evidence in claim.get("gold_evidence") or []:
            chunk_id = str(evidence.get("chunk_id") or "").strip()
            if chunk_id and chunk_id not in seen:
                seen.add(chunk_id)
                chunk_ids.append(chunk_id)

    for evidence in item.get("gold_evidence") or []:
        chunk_id = str(evidence.get("chunk_id") or "").strip()
        if chunk_id and chunk_id not in seen:
            seen.add(chunk_id)
            chunk_ids.append(chunk_id)

    return chunk_ids


def build_embedding_triplets(
    dataset: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    *,
    embedder: Any,
    top_k: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    chunk_by_id: dict[str, dict[str, Any]] = {}
    ordered_chunks: list[dict[str, Any]] = []
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id") or "").strip()
        content = str(chunk.get("content") or "").strip()
        if not chunk_id or not content or chunk_id in chunk_by_id:
            continue
        chunk_by_id[chunk_id] = chunk
        ordered_chunks.append(chunk)

    if not ordered_chunks:
        raise ValueError("Need at least one usable chunk.")

    usable_items: list[tuple[int, dict[str, Any], str, list[str]]] = []
    for item_index, item in enumerate(dataset):
        if item.get("answerability") != "answerable":
            continue
        question = str(item.get("question") or "").strip()
        if not question:
            continue
        gold_chunk_ids = [
            chunk_id for chunk_id in collect_gold_chunk_ids(item) if chunk_id in chunk_by_id
        ]
        if not gold_chunk_ids:
            continue
        usable_items.append((item_index, item, question, gold_chunk_ids))

    if not usable_items:
        raise ValueError("Need at least one usable answerable item.")

    rows: list[dict[str, Any]] = []
    seen_rows: set[tuple[str, str, str]] = set()

    for item_index, item, question, gold_chunk_ids in usable_items:
        source_item_id = _resolve_source_item_id(item, question=question, item_index=item_index)
        split = _stable_split(source_item_id, seed=seed)
        gold_set = set(gold_chunk_ids)
        try:
            negative = _pick_negative(
                question,
                ordered_chunks,
                chunk_by_id,
                gold_set,
                embedder=embedder,
                top_k=top_k,
                seed=seed,
                source_item_id=source_item_id,
            )
        except ValueError:
            continue

        for positive_chunk_id in gold_chunk_ids:
            dedupe_key = (source_item_id, positive_chunk_id, negative["chunk_id"])
            if dedupe_key in seen_rows:
                continue
            seen_rows.add(dedupe_key)
            positive_chunk = chunk_by_id[positive_chunk_id]
            rows.append(
                {
                    "id": f"{source_item_id}:{positive_chunk_id}:{negative['chunk_id']}",
                    "source_item_id": source_item_id,
                    "split": split,
                    "query": question,
                    "positive_chunk_id": positive_chunk_id,
                    "positive": positive_chunk["content"],
                    "negative_chunk_id": negative["chunk_id"],
                    "negative": negative["content"],
                    "negative_type": negative["type"],
                }
            )

    return rows


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _stable_split(source_item_id: str, *, seed: int) -> str:
    digest = hashlib.md5(f"{seed}:{source_item_id}".encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _resolve_source_item_id(item: dict[str, Any], *, question: str, item_index: int) -> str:
    item_id = str(item.get("id") or "").strip()
    if item_id:
        return item_id
    question_digest = hashlib.md5(question.encode("utf-8")).hexdigest()[:12]
    return f"item-{item_index}-{question_digest}"


def _pick_negative(
    question: str,
    ordered_chunks: list[dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
    gold_set: set[str],
    *,
    embedder: Any,
    top_k: int,
    seed: int,
    source_item_id: str,
) -> dict[str, str]:
    ranked = embedder.rank(question, ordered_chunks, top_k)
    for chunk_id, _score in ranked:
        chunk_id = str(chunk_id or "").strip()
        if chunk_id and chunk_id not in gold_set and chunk_id in chunk_by_id:
            return {
                "chunk_id": chunk_id,
                "content": str(chunk_by_id[chunk_id]["content"]),
                "type": "hard",
            }

    easy_candidates = [
        chunk for chunk in ordered_chunks if str(chunk.get("chunk_id") or "").strip() not in gold_set
    ]
    if not easy_candidates:
        raise ValueError("Need at least one non-gold chunk to build negatives.")

    easy_chunk = min(
        easy_candidates,
        key=lambda chunk: hashlib.md5(
            f"{seed}:{source_item_id}:{chunk['chunk_id']}".encode("utf-8")
        ).hexdigest(),
    )
    return {
        "chunk_id": str(easy_chunk["chunk_id"]),
        "content": str(easy_chunk["content"]),
        "type": "easy",
    }

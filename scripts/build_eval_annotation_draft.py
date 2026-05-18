#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chromadb

from app.config import Config


def group_chunks_by_document(
    chunks: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id") or "").strip()
        if not doc_id:
            continue
        grouped.setdefault(doc_id, []).append(chunk)
    return grouped


def is_usable_chunk(chunk: dict[str, Any], *, min_chars: int) -> bool:
    content = str(chunk.get("content") or "").strip()
    return len(content) >= min_chars


def sort_document_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def sort_key(chunk: dict[str, Any]) -> tuple[int, int, str]:
        chunk_level = str(chunk.get("chunk_level") or "")
        child_rank = 0 if chunk_level == "child" else 1
        raw_chunk_index = chunk.get("chunk_index")
        try:
            chunk_index = int(raw_chunk_index)
        except (TypeError, ValueError):
            chunk_index = 0
        chunk_id = str(chunk.get("chunk_id") or "")
        return (child_rank, chunk_index, chunk_id)

    return sorted(chunks, key=sort_key)


def select_representative_chunks(
    chunks: list[dict[str, Any]],
    *,
    questions_per_doc: int,
    min_chars: int,
) -> list[dict[str, Any]]:
    usable = [
        chunk
        for chunk in sort_document_chunks(chunks)
        if is_usable_chunk(chunk, min_chars=min_chars)
    ]
    return usable[: max(0, questions_per_doc)]


def build_kb_prefix(kb_id: str) -> str:
    compact = str(kb_id).strip()[:2].upper()
    return f"KB{compact}"


def build_draft_item(
    *,
    kb_prefix: str,
    doc_index: int,
    question_index: int,
    chunk: dict[str, Any],
    content_preview_chars: int = 0,
) -> dict[str, Any]:
    item_id = f"{kb_prefix}-D{doc_index:03d}-Q{question_index:02d}"
    claim_id = f"{item_id}-C1"
    item = {
        "id": item_id,
        "category": "factual",
        "question": "",
        "answerability": "answerable",
        "expected_claims": [
            {
                "claim_id": claim_id,
                "claim": "",
                "importance": "core",
                "gold_evidence": [
                    {
                        "doc_id": chunk.get("doc_id"),
                        "doc_name": chunk.get("doc_name"),
                        "chunk_id": chunk.get("chunk_id"),
                        "evidence_text": chunk.get("content") or "",
                    }
                ],
            }
        ],
        "ideal_answer": "",
    }
    if content_preview_chars > 0:
        item["_draft_metadata"] = {
            "doc_id": chunk.get("doc_id"),
            "doc_name": chunk.get("doc_name"),
            "chunk_id": chunk.get("chunk_id"),
            "content_preview": str(chunk.get("content") or "")[:content_preview_chars],
        }
    return item


def build_draft_items(
    *,
    chunks_by_doc: dict[str, list[dict[str, Any]]],
    kb_id: str,
    questions_per_doc: int,
    min_chars: int,
    content_preview_chars: int = 0,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    kb_prefix = build_kb_prefix(kb_id)
    for doc_index, (_, chunks) in enumerate(chunks_by_doc.items(), start=1):
        selected = select_representative_chunks(
            chunks,
            questions_per_doc=questions_per_doc,
            min_chars=min_chars,
        )
        for question_index, chunk in enumerate(selected, start=1):
            items.append(
                build_draft_item(
                    kb_prefix=kb_prefix,
                    doc_index=doc_index,
                    question_index=question_index,
                    chunk=chunk,
                    content_preview_chars=content_preview_chars,
                )
            )
    return items


def load_chunks_for_kb(
    kb_id: str,
    *,
    persist_dir: str | Path,
) -> list[dict[str, Any]]:
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection_name = f"kb_{kb_id}"
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        available = [entry.name for entry in client.list_collections()]
        raise SystemExit(
            f"Collection not found: {collection_name}\n"
            f"Persist dir: {persist_dir}\n"
            f"Available collections: {available}"
        ) from exc

    result = collection.get(include=["documents", "metadatas"])
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    chunks: list[dict[str, Any]] = []
    for index, chroma_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) else {}
        content = documents[index] if index < len(documents) else ""
        chunks.append(
            {
                "chunk_id": metadata.get("chunk_id") or chroma_id,
                "doc_id": metadata.get("doc_id"),
                "doc_name": metadata.get("doc_name"),
                "chunk_level": metadata.get("chunk_level"),
                "chunk_index": metadata.get("chunk_index"),
                "content": content or "",
            }
        )
    return chunks


def limit_documents(
    chunks_by_doc: dict[str, list[dict[str, Any]]],
    *,
    doc_limit: int,
) -> dict[str, list[dict[str, Any]]]:
    if doc_limit <= 0:
        return chunks_by_doc
    limited: dict[str, list[dict[str, Any]]] = {}
    for index, (doc_id, chunks) in enumerate(chunks_by_doc.items(), start=1):
        if index > doc_limit:
            break
        limited[doc_id] = chunks
    return limited


def write_json(path: str | Path, items: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_summary(
    *,
    kb_id: str,
    chunks: list[dict[str, Any]],
    items: list[dict[str, Any]],
    documents_seen: int,
    documents_used: int,
    output: str,
) -> dict[str, Any]:
    return {
        "kb_id": kb_id,
        "chunks": len(chunks),
        "documents_seen": documents_seen,
        "documents_used": documents_used,
        "draft_items": len(items),
        "output": output,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build eval annotation drafts from an existing knowledge base",
    )
    parser.add_argument("--kb-id", required=True, help="Knowledge base ID")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument(
        "--doc-limit",
        type=int,
        default=0,
        help="Optional max number of documents",
    )
    parser.add_argument(
        "--questions-per-doc",
        type=int,
        default=2,
        help="Draft questions per document",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=200,
        help="Minimum chunk length",
    )
    parser.add_argument(
        "--include-content-preview",
        type=int,
        default=0,
        help="Optional preview length to include in _draft_metadata",
    )
    parser.add_argument(
        "--persist-dir",
        default=Config.CHROMA_PERSIST_DIRECTORY,
        help="Chroma persist directory",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    chunks = load_chunks_for_kb(args.kb_id, persist_dir=args.persist_dir)
    chunks_by_doc = group_chunks_by_document(chunks)
    limited_chunks_by_doc = limit_documents(chunks_by_doc, doc_limit=args.doc_limit)
    items = build_draft_items(
        chunks_by_doc=limited_chunks_by_doc,
        kb_id=args.kb_id,
        questions_per_doc=args.questions_per_doc,
        min_chars=args.min_chars,
        content_preview_chars=args.include_content_preview,
    )
    if not items:
        raise SystemExit("No usable chunks found for annotation draft generation")

    documents_used = 0
    for document_chunks in limited_chunks_by_doc.values():
        if select_representative_chunks(
            document_chunks,
            questions_per_doc=args.questions_per_doc,
            min_chars=args.min_chars,
        ):
            documents_used += 1

    write_json(args.output, items)
    print(
        json.dumps(
            build_summary(
                kb_id=args.kb_id,
                chunks=chunks,
                items=items,
                documents_seen=len(limited_chunks_by_doc),
                documents_used=documents_used,
                output=args.output,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

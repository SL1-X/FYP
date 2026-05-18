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
from langchain_core.documents import Document as LCDocument

from app.config import Config
from app.models.document import Document as DocumentModel
from app.services.parser_service import parser_service
from app.services.storage_service import storage_service
from app.utils.db import db_session
from app.utils.text_splitter import TextSplitter


def _normalize_strategy(value: str) -> str:
    strategy = str(value or "").strip().lower()
    if strategy not in {"blind", "structure"}:
        raise ValueError("strategy must be one of: blind/structure")
    return strategy


def _default_collection_name(kb_id: str, strategy: str, size: int, overlap: int, seed: int) -> str:
    return f"exp_{kb_id}_{strategy}_s{size}_o{overlap}_seed{seed}"


def _load_documents(kb_id: str, doc_limit: int = 0) -> list[dict[str, Any]]:
    with db_session() as session:
        query = (
            session.query(DocumentModel)
            .filter(DocumentModel.kb_id == kb_id)
            .filter(DocumentModel.status == "completed")
            .order_by(DocumentModel.created_at.asc())
        )
        rows = query.all()
    docs = [
        {
            "id": row.id,
            "name": row.name,
            "file_path": row.file_path,
            "file_type": row.file_type,
        }
        for row in rows
    ]
    if doc_limit > 0:
        docs = docs[:doc_limit]
    return docs


def _remove_collection_if_needed(collection_name: str, persist_dir: str, overwrite: bool) -> None:
    client = chromadb.PersistentClient(path=persist_dir)
    exists = any(c.name == collection_name for c in client.list_collections())
    if exists and overwrite:
        client.delete_collection(collection_name)
    elif exists and not overwrite:
        raise ValueError(
            f"Collection already exists: {collection_name}. Use --overwrite to rebuild."
        )


def _build_chunk_records(
    *,
    kb_id: str,
    documents: list[dict[str, Any]],
    splitter: TextSplitter,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, doc in enumerate(documents, start=1):
        doc_id = doc["id"]
        file_data = storage_service.download_file(doc["file_path"])
        parsed_docs = parser_service.parse(file_data, doc["file_type"])
        chunks = splitter.split_documents(parsed_docs, doc_id=doc_id, file_type=doc["file_type"])
        for chunk in chunks:
            metadata = {
                "doc_id": doc_id,
                "doc_name": doc["name"],
                "chunk_index": chunk["chunk_index"],
                "id": chunk["id"],
                "chunk_id": chunk["id"],
                **(chunk.get("metadata") or {}),
            }
            records.append(
                {
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "metadata": metadata,
                    "doc_progress": f"{idx}/{len(documents)}",
                    "kb_id": kb_id,
                }
            )
        print(
            f"[{idx}/{len(documents)}] doc={doc_id} name={doc['name']} chunks={len(chunks)}"
        )
    return records


def _write_chunks_payload(
    *,
    output_path: Path,
    collection_name: str,
    strategy: str,
    chunk_size: int,
    chunk_overlap: int,
    seed: int,
    records: list[dict[str, Any]],
    kb_id: str,
) -> None:
    payload = {
        "meta": {
            "collection": collection_name,
            "strategy": strategy,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "seed": seed,
            "kb_id": kb_id,
            "count": len(records),
        },
        "chunks": [
            {
                "id": r["id"],
                "chunk_id": r["metadata"].get("chunk_id"),
                "doc_id": r["metadata"].get("doc_id"),
                "doc_name": r["metadata"].get("doc_name"),
                "chunk_index": r["metadata"].get("chunk_index"),
                "chunk_level": r["metadata"].get("chunk_level"),
                "parent_chunk_id": r["metadata"].get("parent_chunk_id"),
                "section_title": r["metadata"].get("section_title"),
                "metadata": r["metadata"],
                "content": r["text"],
            }
            for r in records
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    strategy = _normalize_strategy(args.strategy)
    collection_name = args.collection or _default_collection_name(
        args.source_kb_id,
        strategy,
        args.chunk_size,
        args.chunk_overlap,
        args.seed,
    )
    persist_dir = args.persist_dir or Config.CHROMA_PERSIST_DIRECTORY

    docs = _load_documents(args.source_kb_id, doc_limit=args.doc_limit)
    if not docs:
        raise SystemExit(f"No completed documents found for kb_id={args.source_kb_id}")

    _remove_collection_if_needed(collection_name, persist_dir, overwrite=args.overwrite)

    splitter = TextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        auto_tune=False,
        strategy=strategy,
    )

    records = _build_chunk_records(kb_id=args.source_kb_id, documents=docs, splitter=splitter)
    if not records:
        raise SystemExit("No chunks generated.")

    documents = [
        LCDocument(page_content=r["text"], metadata=r["metadata"])
        for r in records
    ]
    ids = [r["id"] for r in records]
    from app.services.vector_service import vector_service

    vector_service.add_documents(collection_name=collection_name, documents=documents, ids=ids)

    chunk_output = Path(args.chunk_output)
    _write_chunks_payload(
        output_path=chunk_output,
        collection_name=collection_name,
        strategy=strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        seed=args.seed,
        records=records,
        kb_id=args.source_kb_id,
    )

    print(
        json.dumps(
            {
                "collection": collection_name,
                "persist_dir": persist_dir,
                "strategy": strategy,
                "chunk_size": args.chunk_size,
                "chunk_overlap": args.chunk_overlap,
                "seed": args.seed,
                "kb_id": args.source_kb_id,
                "doc_count": len(docs),
                "chunk_count": len(records),
                "chunk_output": str(chunk_output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build strategy-specific chunk collections from one source KB"
    )
    parser.add_argument("--source-kb-id", required=True)
    parser.add_argument("--strategy", required=True, choices=["blind", "structure"])
    parser.add_argument("--chunk-size", type=int, required=True)
    parser.add_argument("--chunk-overlap", type=int, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--persist-dir", default=Config.CHROMA_PERSIST_DIRECTORY)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--doc-limit", type=int, default=0)
    parser.add_argument("--chunk-output", required=True)

    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))

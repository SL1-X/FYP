#!/usr/bin/env python3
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


def normalize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    return {str(k): v for k, v in metadata.items()}


def build_record(chroma_id: str, content: str, metadata: dict[str, Any] | None) -> dict:
    meta = normalize_metadata(metadata)
    return {
        "id": chroma_id,
        "chunk_id": meta.get("chunk_id") or meta.get("id") or chroma_id,
        "doc_id": meta.get("doc_id"),
        "doc_name": meta.get("doc_name"),
        "page": meta.get("page"),
        "chunk_index": meta.get("chunk_index"),
        "chunk_level": meta.get("chunk_level"),
        "parent_chunk_id": meta.get("parent_chunk_id"),
        "section_title": meta.get("section_title"),
        "metadata": meta,
        "content": content or "",
    }


def write_output(path: Path, records: list[dict], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        payload = {"meta": meta, "chunks": records}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def export_chunks(args: argparse.Namespace) -> int:
    collection_name = args.collection or f"kb_{args.kb_id}"
    persist_dir = Path(args.persist_dir or Config.CHROMA_PERSIST_DIRECTORY)
    output = Path(args.output or f"exports/chunks_{collection_name}.jsonl")

    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        available = [c.name for c in client.list_collections()]
        raise SystemExit(
            f"Collection not found: {collection_name}\n"
            f"Persist dir: {persist_dir}\n"
            f"Available collections: {available}"
        ) from exc

    where = {"doc_id": args.doc_id} if args.doc_id else None
    total = collection.count()
    batch_size = max(1, args.batch_size)
    offset = max(0, args.offset)
    remaining = args.limit if args.limit and args.limit > 0 else None
    records: list[dict] = []

    while True:
        current_limit = batch_size if remaining is None else min(batch_size, remaining)
        if current_limit <= 0:
            break

        result = collection.get(
            include=["documents", "metadatas"],
            where=where,
            limit=current_limit,
            offset=offset,
        )
        ids = result.get("ids") or []
        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        if not ids:
            break

        for idx, chroma_id in enumerate(ids):
            content = documents[idx] if idx < len(documents) else ""
            metadata = metadatas[idx] if idx < len(metadatas) else {}
            record = build_record(chroma_id, content, metadata)
            if args.content_preview > 0:
                record["content_preview"] = record["content"][: args.content_preview]
            if not args.include_content:
                record.pop("content", None)
            records.append(record)

        offset += len(ids)
        if remaining is not None:
            remaining -= len(ids)
        if len(ids) < current_limit:
            break

    meta = {
        "collection": collection_name,
        "persist_dir": str(persist_dir),
        "total_collection_count": total,
        "exported_count": len(records),
        "doc_id_filter": args.doc_id,
        "format": "json" if output.suffix.lower() == ".json" else "jsonl",
    }
    write_output(output, records, meta)
    print(json.dumps({"output": str(output), **meta}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export Chroma chunks for RAG evaluation labeling")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--kb-id", help="Knowledge base id; collection name is kb_<kb-id>")
    group.add_argument("--collection", help="Raw Chroma collection name, e.g. kb_xxx")
    parser.add_argument("--doc-id", help="Only export chunks for one document id")
    parser.add_argument("--persist-dir", default=Config.CHROMA_PERSIST_DIRECTORY)
    parser.add_argument("--output", help="Output path; .json writes one JSON object, otherwise JSONL")
    parser.add_argument("--limit", type=int, default=0, help="Max chunks to export; 0 means all")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--include-content", action="store_true", help="Include full chunk text")
    parser.add_argument(
        "--content-preview",
        type=int,
        default=300,
        help="Include a content_preview of this length; 0 disables preview",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(export_chunks(build_parser().parse_args()))

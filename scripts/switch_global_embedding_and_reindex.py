#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.models.document import Document
from app.models.knowledgebase import Knowledgebase
from app.services.document_service import document_service
from app.services.settings_service import settings_service
from app.services.vector_service import vector_service
from app.utils.db import db_session
from app.utils.embedding_factory import EmbeddingFactory


def load_reindex_targets(*, include_failed: bool) -> tuple[list[dict[str, str]], dict[str, int]]:
    targets: list[dict[str, str]] = []
    stats = {
        "knowledgebases": 0,
        "documents_total": 0,
        "documents_completed": 0,
        "documents_failed": 0,
        "documents_pending": 0,
        "documents_processing": 0,
        "reindex_targets": 0,
    }
    with db_session() as session:
        knowledgebases = session.query(Knowledgebase).order_by(Knowledgebase.created_at.asc()).all()
        stats["knowledgebases"] = len(knowledgebases)
        for kb in knowledgebases:
            docs = (
                session.query(Document)
                .filter(Document.kb_id == kb.id)
                .order_by(Document.created_at.asc())
                .all()
            )
            for doc in docs:
                stats["documents_total"] += 1
                status = str(doc.status or "").strip().lower()
                if status == "completed":
                    stats["documents_completed"] += 1
                elif status == "failed":
                    stats["documents_failed"] += 1
                elif status == "pending":
                    stats["documents_pending"] += 1
                elif status == "processing":
                    stats["documents_processing"] += 1

                should_reindex = status == "completed" or (include_failed and status == "failed")
                if not should_reindex:
                    continue

                targets.append(
                    {
                        "kb_id": kb.id,
                        "kb_name": kb.name,
                        "doc_id": doc.id,
                        "doc_name": doc.name,
                        "status": status,
                    }
                )
    stats["reindex_targets"] = len(targets)
    return targets, stats


def switch_global_embedding(*, model_name: str, provider: str) -> dict[str, str]:
    updated = settings_service.update(
        {
            "embedding_provider": provider,
            "embedding_model_name": model_name,
        }
    )
    vector_service.embeddings = EmbeddingFactory.create_embeddings()
    return {
        "embedding_provider": str(updated.get("embedding_provider") or ""),
        "embedding_model_name": str(updated.get("embedding_model_name") or ""),
    }


def run_reindex(targets: list[dict[str, str]]) -> dict[str, object]:
    processed: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []
    for index, target in enumerate(targets, start=1):
        doc_id = target["doc_id"]
        try:
            document_service._process_document(doc_id)
            processed.append(target)
            print(
                f"[{index}/{len(targets)}] reindexed "
                f"kb={target['kb_id']} doc={doc_id} name={target['doc_name']}"
            )
        except Exception as exc:
            failures.append({**target, "error": str(exc)})
            print(
                f"[{index}/{len(targets)}] failed "
                f"kb={target['kb_id']} doc={doc_id} name={target['doc_name']} error={exc}"
            )
    return {
        "processed": len(processed),
        "failed": len(failures),
        "failures": failures,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Switch the global embedding model and reindex completed knowledge base documents",
    )
    parser.add_argument(
        "--model-name",
        required=True,
        help="Global embedding model name or local path",
    )
    parser.add_argument(
        "--provider",
        default="huggingface",
        help="Embedding provider to save in global settings",
    )
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help="Also retry documents currently marked as failed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview target counts without changing settings or rebuilding vectors",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    targets, stats = load_reindex_targets(include_failed=args.include_failed)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "target_model": args.model_name,
                    "provider": args.provider,
                    "stats": stats,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    settings_summary = switch_global_embedding(
        model_name=args.model_name,
        provider=args.provider,
    )
    reindex_summary = run_reindex(targets)
    print(
        json.dumps(
            {
                "mode": "apply",
                "settings": settings_summary,
                "stats": stats,
                "reindex": reindex_summary,
                "next_step": "Restart the app process so long-running services reload the new global embedding model.",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if reindex_summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

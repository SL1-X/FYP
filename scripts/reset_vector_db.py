from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Config
from app.services.bm25_cache_service import bm25_cache_service
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ResetSummary:
    backend: str
    prefix: str
    matched_collections: list[str]
    deleted_collections: list[str]
    failed_collections: dict[str, str]
    bm25_invalidated: list[str]


def _normalize_collection_names(items: Iterable) -> list[str]:
    names: list[str] = []
    for item in items:
        name = getattr(item, "name", None)
        if not name:
            name = str(item)
        if name:
            names.append(str(name))
    return names


def _reset_chroma(prefix: str) -> tuple[list[str], list[str], dict[str, str]]:
    import chromadb

    client = chromadb.PersistentClient(path=Config.CHROMA_PERSIST_DIRECTORY)
    all_names = _normalize_collection_names(client.list_collections())
    matched = [name for name in all_names if name.startswith(prefix)]
    deleted: list[str] = []
    failed: dict[str, str] = {}
    for name in matched:
        try:
            client.delete_collection(name=name)
            deleted.append(name)
        except Exception as exc:  # pragma: no cover - backend dependent
            failed[name] = str(exc)
    return matched, deleted, failed


def _reset_milvus(prefix: str) -> tuple[list[str], list[str], dict[str, str]]:
    from pymilvus import connections, utility

    connections.connect(alias="default", host=Config.MILVUS_HOST, port=Config.MILVUS_PORT)
    all_names = _normalize_collection_names(utility.list_collections())
    matched = [name for name in all_names if name.startswith(prefix)]
    deleted: list[str] = []
    failed: dict[str, str] = {}
    for name in matched:
        try:
            utility.drop_collection(name)
            deleted.append(name)
        except Exception as exc:  # pragma: no cover - backend dependent
            failed[name] = str(exc)
    connections.disconnect(alias="default")
    return matched, deleted, failed


def reset_vector_db(prefix: str = "kb_") -> ResetSummary:
    backend = str(Config.VECTOR_DB_TYPE or "").strip().lower()
    if backend == "chroma":
        matched, deleted, failed = _reset_chroma(prefix)
    elif backend == "milvus":
        matched, deleted, failed = _reset_milvus(prefix)
    else:
        raise ValueError(f"Unsupported vector database backend: {backend}")

    bm25_invalidated: list[str] = []
    for name in matched:
        try:
            bm25_cache_service.invalidate(name)
            bm25_invalidated.append(name)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to invalidate BM25 cache for %s: %s", name, exc)

    return ResetSummary(
        backend=backend,
        prefix=prefix,
        matched_collections=matched,
        deleted_collections=deleted,
        failed_collections=failed,
        bm25_invalidated=bm25_invalidated,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Drop KB vector collections and clear BM25 cache for a clean re-ingestion run."
    )
    parser.add_argument(
        "--prefix",
        default="kb_",
        help="Collection name prefix to delete (default: kb_).",
    )
    args = parser.parse_args()

    summary = reset_vector_db(prefix=args.prefix)
    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    return 0 if not summary.failed_collections else 1


if __name__ == "__main__":
    raise SystemExit(main())

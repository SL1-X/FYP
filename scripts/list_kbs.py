#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chromadb

from app.config import Config
from app.models.document import Document
from app.models.knowledgebase import Knowledgebase
from app.utils.db import db_session


def chroma_counts() -> dict[str, int]:
    client = chromadb.PersistentClient(path=Config.CHROMA_PERSIST_DIRECTORY)
    counts = {}
    for collection_info in client.list_collections():
        name = collection_info.name
        kb_id = name.removeprefix("kb_") if name.startswith("kb_") else name
        counts[kb_id] = client.get_collection(name).count()
    return counts


def list_kbs(show_chroma: bool) -> int:
    counts = chroma_counts() if show_chroma else {}
    with db_session() as session:
        kbs = session.query(Knowledgebase).order_by(Knowledgebase.created_at.desc()).all()
        if not kbs:
            print("No knowledgebases found.")
            return 0

        print("kb_id\tname\tdocs\tcompleted_docs\tdb_chunks\tchroma_chunks")
        for kb in kbs:
            docs = session.query(Document).filter_by(kb_id=kb.id).all()
            completed = [doc for doc in docs if doc.status == "completed"]
            db_chunks = sum((doc.chunk_count or 0) for doc in completed)
            chroma_chunks = counts.get(kb.id, "-") if show_chroma else "-"
            print(
                f"{kb.id}\t{kb.name}\t{len(docs)}\t"
                f"{len(completed)}\t{db_chunks}\t{chroma_chunks}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="List knowledge base IDs")
    parser.add_argument(
        "--no-chroma",
        action="store_true",
        help="Skip Chroma collection counts",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    raise SystemExit(list_kbs(show_chroma=not args.no_chroma))

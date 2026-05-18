from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone

from app.models.document import Document as DocumentModel
from app.services.document_service import document_service
from app.services.vector_service import vector_service


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MigrationState:
    path: str
    payload: dict

    @classmethod
    def load(cls, path: str):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        else:
            payload = {"success": {}, "failed": {}}
        payload.setdefault("success", {})
        payload.setdefault("failed", {})
        return cls(path=path, payload=payload)

    def save(self):
        tmp_path = f"{self.path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.path)

    def is_success(self, doc_id: str) -> bool:
        return doc_id in self.payload.get("success", {})

    def mark_success(self, doc_id: str):
        self.payload["failed"].pop(doc_id, None)
        self.payload["success"][doc_id] = {"updated_at": utc_now_iso()}
        self.save()

    def mark_failed(self, doc_id: str, error: str):
        self.payload["success"].pop(doc_id, None)
        self.payload["failed"][doc_id] = {
            "updated_at": utc_now_iso(),
            "error": str(error)[:800],
        }
        self.save()

    def failed_doc_ids(self):
        return set(self.payload.get("failed", {}).keys())


def parse_args():
    parser = argparse.ArgumentParser(description="批量迁移老文档到 Docling 解析链路")
    parser.add_argument("--kb-id", required=True, help="目标知识库 ID")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="本次最多处理文档数量（默认 10）",
    )
    parser.add_argument(
        "--state-file",
        default="logs/migration_state.json",
        help="迁移状态文件路径（默认 logs/migration_state.json）",
    )
    parser.add_argument(
        "--only-failed",
        action="store_true",
        help="仅重试 state 中失败过的文档",
    )
    return parser.parse_args()


def fetch_docs(kb_id: str):
    with document_service.session() as session:
        rows = (
            session.query(DocumentModel)
            .filter(DocumentModel.kb_id == kb_id, DocumentModel.file_type == "pdf")
            .order_by(DocumentModel.created_at.asc())
            .all()
        )
        return [
            {
                "id": row.id,
                "kb_id": row.kb_id,
                "name": row.name,
                "file_type": row.file_type,
            }
            for row in rows
        ]


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.state_file) or ".", exist_ok=True)

    state = MigrationState.load(args.state_file)
    docs = fetch_docs(args.kb_id)
    if args.only_failed:
        failed_ids = state.failed_doc_ids()
        docs = [doc for doc in docs if doc["id"] in failed_ids]

    candidates = [doc for doc in docs if not state.is_success(doc["id"])]
    if args.batch_size > 0:
        candidates = candidates[: args.batch_size]

    print(
        json.dumps(
            {
                "kb_id": args.kb_id,
                "total_docs": len(docs),
                "to_process": len(candidates),
                "batch_size": args.batch_size,
                "only_failed": bool(args.only_failed),
                "state_file": args.state_file,
            },
            ensure_ascii=False,
        )
    )

    processed = 0
    succeeded = 0
    failed = 0
    collection_name = f"kb_{args.kb_id}"
    for doc in candidates:
        doc_id = doc["id"]
        processed += 1
        print(f"[{processed}/{len(candidates)}] migrating doc_id={doc_id} name={doc['name']}")
        try:
            # 先删除旧向量，避免重复索引
            vector_service.delete_documents(
                collection_name=collection_name,
                filter={"doc_id": doc_id},
            )
        except Exception as e:
            print(f"  warning: delete old vectors failed for {doc_id}: {e}")

        try:
            # 单文档隔离：失败不会中断整个批处理
            document_service._process_document(doc_id)  # noqa: SLF001
            status = document_service.get_status(doc_id)
            if status.get("status") == "completed":
                state.mark_success(doc_id)
                succeeded += 1
                print(f"  success: {doc_id} chunk_count={status.get('chunk_count')}")
            else:
                err = status.get("error_message") or f"unexpected status={status.get('status')}"
                state.mark_failed(doc_id, err)
                failed += 1
                print(f"  failed: {doc_id} err={err}")
        except Exception as e:
            state.mark_failed(doc_id, str(e))
            failed += 1
            print(f"  failed: {doc_id} err={e}")

    print(
        json.dumps(
            {
                "processed": processed,
                "succeeded": succeeded,
                "failed": failed,
                "remaining_unprocessed": max(len(docs) - len(state.payload.get("success", {})), 0),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

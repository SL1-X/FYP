#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class SentenceTransformerRanker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer, util

        self.model = SentenceTransformer(model_name)
        self.util = util
        self._cached_document_ids: tuple[str, ...] = ()
        self._cached_documents: list[dict[str, Any]] = []
        self._cached_embeddings = None

    def _prepare_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], Any]:
        usable_documents = [
            document
            for document in documents
            if str(document.get("chunk_id") or "").strip()
            and str(document.get("content") or "").strip()
        ]
        if not usable_documents:
            return [], None

        document_ids = tuple(str(document["chunk_id"]) for document in usable_documents)
        if document_ids != self._cached_document_ids:
            self._cached_document_ids = document_ids
            self._cached_documents = usable_documents
            self._cached_embeddings = self.model.encode(
                [document["content"] for document in usable_documents],
                convert_to_tensor=True,
            )
        return self._cached_documents, self._cached_embeddings

    def rank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int,
    ) -> list[tuple[str, float]]:
        if not documents or top_k <= 0:
            return []

        usable_documents, doc_embeddings = self._prepare_documents(documents)
        if not usable_documents:
            return []

        query_embedding = self.model.encode(query, convert_to_tensor=True)
        similarities = self.util.cos_sim(query_embedding, doc_embeddings)[0]
        ranked_pairs = [
            (str(document["chunk_id"]), float(score))
            for document, score in zip(usable_documents, similarities)
        ]
        ranked_pairs.sort(key=lambda item: item[1], reverse=True)
        return ranked_pairs[:top_k]


def load_embedding_dataset_helpers() -> tuple[Any, Any, Any, Any]:
    module_path = ROOT_DIR / "app" / "training" / "embedding_dataset.py"
    spec = importlib.util.spec_from_file_location(
        "task3_embedding_dataset_helpers",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load embedding dataset helpers from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return (
        module.load_dataset,
        module.load_chunks,
        module.build_embedding_triplets,
        module.write_jsonl,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build embedding triplet training examples from an eval dataset",
    )
    parser.add_argument("--dataset", required=True, help="Path to eval dataset JSON")
    parser.add_argument("--chunks", required=True, help="Path to exported chunks JSON")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument(
        "--embedding-model",
        required=True,
        help="SentenceTransformer model name or local path",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Top ranked chunks to inspect")
    parser.add_argument("--seed", type=int, default=42, help="Seed for stable split assignment")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="If > 0, only use the first N dataset items",
    )
    return parser


def limit_dataset(dataset: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    if limit > 0:
        return dataset[:limit]
    return dataset


def build_summary(
    *,
    output_path: str,
    dataset_items: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    examples: list[dict[str, Any]],
) -> dict[str, Any]:
    split_counts = Counter(str(example.get("split") or "") for example in examples)
    negative_type_counts = Counter(str(example.get("negative_type") or "") for example in examples)
    split_counts.pop("", None)
    negative_type_counts.pop("", None)
    return {
        "dataset": len(dataset_items),
        "chunks": len(chunks),
        "output": output_path,
        "examples": len(examples),
        "splits": dict(split_counts),
        "negative_types": dict(negative_type_counts),
    }


def main() -> int:
    args = build_parser().parse_args()
    load_dataset, load_chunks, build_embedding_triplets, write_jsonl = (
        load_embedding_dataset_helpers()
    )
    dataset = limit_dataset(load_dataset(args.dataset), limit=args.limit)
    chunks = load_chunks(args.chunks)
    ranker = SentenceTransformerRanker(args.embedding_model)
    examples = build_embedding_triplets(
        dataset,
        chunks,
        embedder=ranker,
        top_k=args.top_k,
        seed=args.seed,
    )
    write_jsonl(args.output, examples)
    print(
        json.dumps(
            build_summary(
                output_path=args.output,
                dataset_items=dataset,
                chunks=chunks,
                examples=examples,
            ),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

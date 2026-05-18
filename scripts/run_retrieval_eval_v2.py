#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import chromadb
import jieba
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DEFAULT_DATASET = "eval_dataset_v2.json"
DEFAULT_CHUNKS = "exports/chunks_aec382497b184202acf87360822804d9_full.json"


class SemanticEvidenceMatcher:
    def __init__(self, model_name: str):
        from sentence_transformers import util

        self.model = SentenceTransformer(model_name)
        self.util = util
        self._emb_cache: dict[str, Any] = {}

    def _embed(self, text: str):
        key = text or ""
        if key in self._emb_cache:
            return self._emb_cache[key]
        emb = self.model.encode(key, convert_to_tensor=True, normalize_embeddings=True)
        self._emb_cache[key] = emb
        return emb

    def score(self, left: str, right: str) -> float:
        if not (left or "").strip() or not (right or "").strip():
            return 0.0
        l_emb = self._embed(left)
        r_emb = self._embed(right)
        return float(self.util.cos_sim(l_emb, r_emb).item())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def tokenize(text: str) -> list[str]:
    stopwords = {
        "的",
        "了",
        "在",
        "是",
        "和",
        "有",
        "与",
        "对",
        "等",
        "为",
        "也",
        "就",
        "都",
        "要",
        "可以",
        "会",
        "能",
        "而",
        "及",
        "或",
    }
    if re.search(r"[\u4e00-\u9fff]", text or ""):
        return [
            w.strip().lower()
            for w in jieba.lcut(text)
            if len(w.strip()) > 1 and w.strip() not in stopwords
        ]
    return re.findall(r"[a-zA-Z0-9_]{2,}", (text or "").lower())


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def lexical_recall(evidence_text: str, candidate_text: str) -> float:
    evidence_tokens = tokenize(evidence_text)
    candidate_tokens = set(tokenize(candidate_text))
    if not evidence_tokens:
        return 0.0
    overlap = sum(1 for t in evidence_tokens if t in candidate_tokens)
    return overlap / len(evidence_tokens)


def gold_chunk_ids(item: dict) -> list[str]:
    ids: list[str] = []
    for claim in item.get("expected_claims") or []:
        for evidence in claim.get("gold_evidence") or []:
            chunk_id = evidence.get("chunk_id")
            if chunk_id and chunk_id not in ids:
                ids.append(chunk_id)
    return ids


def gold_evidences(item: dict) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for claim in item.get("expected_claims") or []:
        for evidence in claim.get("gold_evidence") or []:
            text = str(evidence.get("evidence_text") or "").strip()
            if not text:
                continue
            rows.append(
                {
                    "doc_id": str(evidence.get("doc_id") or "").strip(),
                    "evidence_text": text,
                }
            )
    return rows


def is_child_chunk_id(chunk_id: str) -> bool:
    cid = (chunk_id or "").strip()
    if not cid:
        return False
    if cid.endswith("_c") or cid.endswith("-c"):
        return True
    return bool(re.search(r"_c\d+$", cid))


def chunk_level_lookup(chunks: list[dict]) -> dict[str, str]:
    mapping = {}
    for chunk in chunks or []:
        chunk_id = str(chunk.get("chunk_id") or "").strip()
        if not chunk_id:
            continue
        level = str(
            chunk.get("chunk_level")
            or (chunk.get("metadata") or {}).get("chunk_level")
            or ""
        ).strip().lower()
        mapping[chunk_id] = level
    return mapping


def chunk_payload_map(chunks: list[dict]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for chunk in chunks or []:
        chunk_id = str(chunk.get("chunk_id") or chunk.get("id") or "").strip()
        if not chunk_id:
            continue
        metadata = dict(chunk.get("metadata") or {})
        mapping[chunk_id] = {
            "chunk_id": chunk_id,
            "doc_id": str(chunk.get("doc_id") or metadata.get("doc_id") or "").strip(),
            "content": str(chunk.get("content") or ""),
            "chunk_level": str(
                chunk.get("chunk_level") or metadata.get("chunk_level") or ""
            ).strip().lower(),
        }
    return mapping


def filter_retrieved_ids(
    retrieved: list[tuple[str, float]],
    *,
    child_only: bool,
    level_map: dict[str, str],
) -> list[str]:
    ids = []
    for chunk_id, _ in retrieved:
        if not chunk_id:
            continue
        if child_only:
            level = (level_map.get(chunk_id) or "").strip().lower()
            if level and level != "child":
                continue
            if not level and not is_child_chunk_id(chunk_id):
                continue
        ids.append(chunk_id)
    return ids


def metrics_chunk_id(gold_ids: list[str], retrieved_ids: list[str]) -> dict[str, Any]:
    if not gold_ids:
        return {
            "gold_chunks": [],
            "retrieved_chunks": retrieved_ids,
            "hit": None,
            "recall": None,
            "precision": None,
            "mrr": None,
            "ndcg": None,
        }
    gold = set(gold_ids)
    hits = [chunk_id for chunk_id in retrieved_ids if chunk_id in gold]
    first_rank = next(
        (idx + 1 for idx, chunk_id in enumerate(retrieved_ids) if chunk_id in gold),
        None,
    )
    dcg = 0.0
    for idx, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in gold:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gold), len(retrieved_ids))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return {
        "gold_chunks": gold_ids,
        "retrieved_chunks": retrieved_ids,
        "hit": bool(hits),
        "hit_chunks": list(dict.fromkeys(hits)),
        "recall": round(len(set(hits)) / len(gold), 4),
        "precision": round(len(hits) / len(retrieved_ids), 4) if retrieved_ids else 0.0,
        "mrr": round(1.0 / first_rank, 4) if first_rank else 0.0,
        "ndcg": round(dcg / idcg, 4) if idcg else 0.0,
    }


def _evidence_matches_chunk(
    *,
    evidence: dict[str, str],
    chunk: dict[str, Any],
    lexical_threshold: float,
    semantic_threshold: float,
    semantic_matcher: SemanticEvidenceMatcher | None,
) -> bool:
    evidence_doc_id = str(evidence.get("doc_id") or "").strip()
    evidence_text = str(evidence.get("evidence_text") or "").strip()
    if not evidence_text:
        return False

    chunk_doc_id = str(chunk.get("doc_id") or "").strip()
    chunk_text = str(chunk.get("content") or "")
    if evidence_doc_id and chunk_doc_id and evidence_doc_id != chunk_doc_id:
        return False
    if not chunk_text.strip():
        return False

    evidence_norm = normalize_text(evidence_text)
    chunk_norm = normalize_text(chunk_text)
    if evidence_norm and evidence_norm in chunk_norm:
        return True

    if lexical_recall(evidence_text, chunk_text) >= lexical_threshold:
        return True

    if semantic_matcher is not None:
        score = semantic_matcher.score(evidence_text, chunk_text)
        if score >= semantic_threshold:
            return True
    return False


def metrics_evidence_text(
    evidences: list[dict[str, str]],
    retrieved_chunks: list[dict[str, Any]],
    *,
    lexical_threshold: float,
    semantic_threshold: float,
    semantic_matcher: SemanticEvidenceMatcher | None,
) -> dict[str, Any]:
    if not evidences:
        return {
            "gold_chunks": [],
            "retrieved_chunks": [c.get("chunk_id") for c in retrieved_chunks],
            "hit": None,
            "recall": None,
            "precision": None,
            "mrr": None,
            "ndcg": None,
        }

    evidence_hit = [False] * len(evidences)
    relevant_by_rank: list[bool] = []
    hit_chunks: list[str] = []

    for chunk in retrieved_chunks:
        matched_any = False
        for idx, evidence in enumerate(evidences):
            if _evidence_matches_chunk(
                evidence=evidence,
                chunk=chunk,
                lexical_threshold=lexical_threshold,
                semantic_threshold=semantic_threshold,
                semantic_matcher=semantic_matcher,
            ):
                evidence_hit[idx] = True
                matched_any = True
        relevant_by_rank.append(matched_any)
        if matched_any:
            chunk_id = str(chunk.get("chunk_id") or "")
            if chunk_id and chunk_id not in hit_chunks:
                hit_chunks.append(chunk_id)

    matched_count = sum(1 for x in evidence_hit if x)
    hit = matched_count > 0
    recall = matched_count / len(evidences)

    relevant_hits = sum(1 for x in relevant_by_rank if x)
    precision = relevant_hits / len(retrieved_chunks) if retrieved_chunks else 0.0

    first_rank = next((idx + 1 for idx, rel in enumerate(relevant_by_rank) if rel), None)
    mrr = 1.0 / first_rank if first_rank else 0.0

    dcg = 0.0
    for idx, rel in enumerate(relevant_by_rank, start=1):
        if rel:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(matched_count, len(retrieved_chunks))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg else 0.0

    return {
        "gold_chunks": [
            f"{(e.get('doc_id') or '')}:{normalize_text(e.get('evidence_text') or '')[:64]}"
            for e in evidences
        ],
        "retrieved_chunks": [c.get("chunk_id") for c in retrieved_chunks],
        "hit": hit,
        "hit_chunks": hit_chunks,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "mrr": round(mrr, 4),
        "ndcg": round(ndcg, 4),
    }


def vector_search(
    *,
    collection_name: str,
    persist_dir: str,
    embedder: SentenceTransformer,
    query: str,
    top_k: int,
    threshold: float,
) -> list[tuple[str, float]]:
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_collection(collection_name)
    query_embedding = embedder.encode(query, normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k * 3,
        include=["distances"],
    )
    ids = (results.get("ids") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]
    scored = []
    for chunk_id, distance in zip(ids, distances):
        score = 1.0 / (1.0 + float(distance))
        if score >= threshold:
            scored.append((chunk_id, score))
    scored.sort(key=lambda row: row[1], reverse=True)
    return scored[:top_k]


def keyword_search(chunks: list[dict], query: str, top_k: int, threshold: float) -> list[tuple[str, float]]:
    tokenized_docs = [tokenize(chunk.get("content", "")) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_docs)
    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)
    max_score = float(np.max(scores)) if len(scores) > 0 and np.max(scores) > 0 else 1.0
    normalized = scores / max_score if max_score > 0 else scores
    ranked_indices = np.argsort(normalized)[::-1][: top_k * 3]
    scored = []
    for idx in ranked_indices:
        score = max(0.0, min(1.0, float(normalized[idx])))
        if score >= threshold:
            scored.append((chunks[idx]["chunk_id"], score))
    return scored[:top_k]


def hybrid_search(
    vector_results: list[tuple[str, float]],
    keyword_results: list[tuple[str, float]],
    top_k: int,
    vector_weight: float,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    keyword_weight = 1.0 - vector_weight
    ranks: dict[str, dict[str, float]] = {}
    for rank, (chunk_id, score) in enumerate(vector_results, start=1):
        ranks.setdefault(chunk_id, {})["vector_rank"] = rank
        ranks[chunk_id]["vector_score"] = score
    for rank, (chunk_id, score) in enumerate(keyword_results, start=1):
        ranks.setdefault(chunk_id, {})["keyword_rank"] = rank
        ranks[chunk_id]["keyword_score"] = score

    scored = []
    for chunk_id, info in ranks.items():
        vector_rank = info.get("vector_rank", rrf_k + 1)
        keyword_rank = info.get("keyword_rank", rrf_k + 1)
        score = vector_weight / (rrf_k + vector_rank) + keyword_weight / (rrf_k + keyword_rank)
        scored.append((chunk_id, score))
    scored.sort(key=lambda row: row[1], reverse=True)
    return scored[:top_k]


def mean(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return round(statistics.mean(clean), 4) if clean else None


def run(args: argparse.Namespace) -> int:
    dataset = load_json(Path(args.dataset))
    chunks_payload = load_json(Path(args.chunks))
    chunks = chunks_payload["chunks"]
    chunk_map = chunk_payload_map(chunks)
    level_map = chunk_level_lookup(chunks)
    collection_name = args.collection or chunks_payload["meta"]["collection"]

    if args.limit > 0:
        dataset = dataset[: args.limit]

    embedder = None
    if args.retrieval_mode in {"vector", "hybrid"}:
        embedder = SentenceTransformer(args.embedding_model)

    semantic_matcher = None
    if args.match_protocol == "evidence_text":
        semantic_matcher = SemanticEvidenceMatcher(args.evidence_semantic_model)

    results = []
    for idx, item in enumerate(dataset, start=1):
        question = item.get("question", "")
        vector_results = []
        if embedder is not None:
            vector_results = vector_search(
                collection_name=collection_name,
                persist_dir=args.persist_dir,
                embedder=embedder,
                query=question,
                top_k=args.top_k,
                threshold=args.vector_threshold,
            )
        keyword_results = keyword_search(
            chunks=chunks,
            query=question,
            top_k=args.top_k,
            threshold=args.keyword_threshold,
        )
        if args.retrieval_mode == "vector":
            retrieved = vector_results
        elif args.retrieval_mode == "keyword":
            retrieved = keyword_results
        else:
            retrieved = hybrid_search(vector_results, keyword_results, args.top_k, args.vector_weight)

        retrieved_ids = filter_retrieved_ids(
            retrieved,
            child_only=bool(args.eval_child_only),
            level_map=level_map,
        )

        if args.match_protocol == "chunk_id":
            metric_payload = metrics_chunk_id(gold_chunk_ids(item), retrieved_ids)
        else:
            retrieved_chunks = [chunk_map[cid] for cid in retrieved_ids if cid in chunk_map]
            metric_payload = metrics_evidence_text(
                gold_evidences(item),
                retrieved_chunks,
                lexical_threshold=args.evidence_lexical_threshold,
                semantic_threshold=args.evidence_semantic_threshold,
                semantic_matcher=semantic_matcher,
            )

        row = {
            "id": item.get("id"),
            "category": item.get("category"),
            "answerability": item.get("answerability"),
            "question": question,
            "metrics": metric_payload,
            "scores": [
                {"chunk_id": chunk_id, "score": round(score, 6)}
                for chunk_id, score in retrieved
            ],
        }
        results.append(row)
        print(
            f"[{idx}/{len(dataset)}] {row['id']} "
            f"hit={row['metrics']['hit']} recall={row['metrics']['recall']} "
            f"precision={row['metrics']['precision']} mrr={row['metrics']['mrr']}"
        )

    answerable = [r for r in results if r["answerability"] == "answerable"]
    summary = {
        "sample_size": len(results),
        "answerable_count": len(answerable),
        "retrieval_mode": args.retrieval_mode,
        "top_k": args.top_k,
        "match_protocol": args.match_protocol,
        "hit_rate": mean([1.0 if r["metrics"]["hit"] else 0.0 for r in answerable]),
        "avg_recall": mean([r["metrics"]["recall"] for r in answerable]),
        "avg_precision": mean([r["metrics"]["precision"] for r in answerable]),
        "avg_mrr": mean([r["metrics"]["mrr"] for r in answerable]),
        "avg_ndcg": mean([r["metrics"]["ndcg"] for r in answerable]),
    }
    report = {
        "meta": {
            "dataset": args.dataset,
            "chunks": args.chunks,
            "collection": collection_name,
            "persist_dir": args.persist_dir,
            "embedding_model": args.embedding_model,
            "retrieval_mode": args.retrieval_mode,
            "top_k": args.top_k,
            "eval_child_only": bool(args.eval_child_only),
            "vector_threshold": args.vector_threshold,
            "keyword_threshold": args.keyword_threshold,
            "vector_weight": args.vector_weight,
            "match_protocol": args.match_protocol,
            "evidence_lexical_threshold": args.evidence_lexical_threshold,
            "evidence_semantic_threshold": args.evidence_semantic_threshold,
            "evidence_semantic_model": args.evidence_semantic_model,
        },
        "summary": summary,
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Retrieval Evaluation Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Report written to: {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local retrieval-only eval for eval_dataset_v2")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--chunks", default=DEFAULT_CHUNKS)
    parser.add_argument("--collection")
    parser.add_argument("--persist-dir", default="chroma_db")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--retrieval-mode", default="hybrid", choices=["vector", "keyword", "hybrid"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--vector-threshold", type=float, default=0.2)
    parser.add_argument("--keyword-threshold", type=float, default=0.5)
    parser.add_argument("--vector-weight", type=float, default=0.5)
    parser.add_argument("--eval-child-only", dest="eval_child_only", action="store_true")
    parser.add_argument("--eval-mixed-chunks", dest="eval_child_only", action="store_false")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default="logs/retrieval_eval_v2.json")

    parser.add_argument(
        "--match-protocol",
        default="chunk_id",
        choices=["chunk_id", "evidence_text"],
        help="chunk_id keeps legacy exact-id matching; evidence_text uses doc_id+evidence_text alignment",
    )
    parser.add_argument("--evidence-lexical-threshold", type=float, default=0.7)
    parser.add_argument("--evidence-semantic-threshold", type=float, default=0.82)
    parser.add_argument("--evidence-semantic-model", default="BAAI/bge-m3")

    parser.set_defaults(eval_child_only=True)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))

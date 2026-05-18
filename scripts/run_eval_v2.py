#!/usr/bin/env python3
import argparse
import json
import math
import re
import statistics
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import jieba

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def token_set(text: str) -> set[str]:
    return set(TOKEN_RE.findall(normalize(text)))


def lexical_score(expected: str, answer: str) -> float:
    expected_norm = normalize(expected)
    answer_norm = normalize(answer)
    if not expected_norm or not answer_norm:
        return 0.0
    if expected_norm in answer_norm:
        return 1.0
    expected_tokens = token_set(expected)
    answer_tokens = token_set(answer)
    if not expected_tokens or not answer_tokens:
        return 0.0
    overlap = len(expected_tokens & answer_tokens)
    recall = overlap / len(expected_tokens)
    precision = overlap / len(answer_tokens)
    if recall + precision == 0:
        return 0.0
    return 2 * recall * precision / (recall + precision)


class SemanticScorer:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer, util

        self.model = SentenceTransformer(model_name)
        self.util = util

    def score(self, expected: str, answer: str) -> float:
        expected = (expected or "").strip()
        answer = (answer or "").strip()
        if not expected or not answer:
            return 0.0
        emb = self.model.encode([expected, answer], convert_to_tensor=True)
        sim = self.util.cos_sim(emb[0], emb[1]).item()
        return max(0.0, min(1.0, float((sim + 1.0) / 2.0)))


class EvidenceSemanticMatcher:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer, util

        self.model = SentenceTransformer(model_name)
        self.util = util
        self._emb_cache: dict[str, Any] = {}

    def _embed(self, text: str):
        key = (text or "").strip()
        if key in self._emb_cache:
            return self._emb_cache[key]
        emb = self.model.encode(key, convert_to_tensor=True, normalize_embeddings=True)
        self._emb_cache[key] = emb
        return emb

    def score(self, left: str, right: str) -> float:
        left = (left or "").strip()
        right = (right or "").strip()
        if not left or not right:
            return 0.0
        l_emb = self._embed(left)
        r_emb = self._embed(right)
        return float(self.util.cos_sim(l_emb, r_emb).item())


@lru_cache(maxsize=1)
def _runtime_dependencies() -> dict[str, Any]:
    from app import create_app
    from app.models.document import Document
    from app.models.knowledgebase import Knowledgebase
    from app.services.answer_evaluator_service import answer_evaluator_service
    from app.services.chat_service import chat_service
    from app.services.retrieval_service import retrieval_service
    from app.utils.db import db_session

    return {
        "create_app": create_app,
        "Document": Document,
        "Knowledgebase": Knowledgebase,
        "answer_evaluator_service": answer_evaluator_service,
        "chat_service": chat_service,
        "retrieval_service": retrieval_service,
        "db_session": db_session,
    }


@lru_cache(maxsize=1)
def _judge_dependencies() -> dict[str, Any]:
    from app.services.judge_evaluator_service import (
        CrossEncoderJudgeEvaluator,
        summarize_judge_evaluations,
    )

    return {
        "CrossEncoderJudgeEvaluator": CrossEncoderJudgeEvaluator,
        "summarize_judge_evaluations": summarize_judge_evaluations,
    }


def _disabled_judge_evaluation(threshold: float | None = None) -> dict[str, Any]:
    return {
        "enabled": False,
        "score": None,
        "passed": None,
        "threshold": threshold,
    }


@dataclass
class EvalItemResult:
    id: str
    category: str
    question: str
    answerability: str
    answer: str
    retrieved_chunks: int
    latency_seconds: float
    retrieval: dict[str, Any]
    answer_eval: dict[str, Any]
    judge_eval: dict[str, Any]
    missed_claims: list[str]
    failure_modes: list[str]
    sources: list[dict[str, Any]]


def gold_chunk_ids(item: dict) -> list[str]:
    ids: list[str] = []
    for claim in item.get("expected_claims") or []:
        for evidence in claim.get("gold_evidence") or []:
            chunk_id = evidence.get("chunk_id")
            if chunk_id and chunk_id not in ids:
                ids.append(chunk_id)
    for evidence in item.get("gold_evidence") or []:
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


def _tokenize_text(text: str) -> list[str]:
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
    raw = text or ""
    if re.search(r"[\u4e00-\u9fff]", raw):
        return [
            w.strip().lower()
            for w in jieba.lcut(raw)
            if len(w.strip()) > 1 and w.strip() not in stopwords
        ]
    return re.findall(r"[a-zA-Z0-9_]{2,}", raw.lower())


def _lexical_recall(evidence_text: str, candidate_text: str) -> float:
    evidence_tokens = _tokenize_text(evidence_text)
    candidate_tokens = set(_tokenize_text(candidate_text))
    if not evidence_tokens:
        return 0.0
    overlap = sum(1 for token in evidence_tokens if token in candidate_tokens)
    return overlap / len(evidence_tokens)


def _evidence_matches_source(
    *,
    evidence: dict[str, str],
    source: dict[str, Any],
    lexical_threshold: float,
    semantic_threshold: float,
    semantic_matcher: EvidenceSemanticMatcher | None,
) -> bool:
    evidence_doc_id = str(evidence.get("doc_id") or "").strip()
    evidence_text = str(evidence.get("evidence_text") or "").strip()
    source_doc_id = str(source.get("doc_id") or "").strip()
    source_text = str(source.get("content") or "").strip()

    if not evidence_text or not source_text:
        return False
    if evidence_doc_id and source_doc_id and evidence_doc_id != source_doc_id:
        return False

    if normalize(evidence_text) in normalize(source_text):
        return True
    if _lexical_recall(evidence_text, source_text) >= lexical_threshold:
        return True
    if semantic_matcher is not None and semantic_matcher.score(evidence_text, source_text) >= semantic_threshold:
        return True
    return False


def retrieval_metrics_by_evidence(
    evidences: list[dict[str, str]],
    sources: list[dict[str, Any]],
    *,
    lexical_threshold: float,
    semantic_threshold: float,
    semantic_matcher: EvidenceSemanticMatcher | None,
) -> dict[str, Any]:
    if not evidences:
        return {
            "gold_chunks": [],
            "retrieved_chunks": [s.get("chunk_id") for s in sources],
            "hit": None,
            "recall": None,
            "precision": None,
            "mrr": None,
            "ndcg": None,
        }

    evidence_hit = [False] * len(evidences)
    relevant_by_rank: list[bool] = []
    hit_chunks: list[str] = []

    for source in sources:
        matched_any = False
        for idx, evidence in enumerate(evidences):
            if _evidence_matches_source(
                evidence=evidence,
                source=source,
                lexical_threshold=lexical_threshold,
                semantic_threshold=semantic_threshold,
                semantic_matcher=semantic_matcher,
            ):
                evidence_hit[idx] = True
                matched_any = True
        relevant_by_rank.append(matched_any)
        if matched_any:
            chunk_id = str(source.get("chunk_id") or "").strip()
            if chunk_id and chunk_id not in hit_chunks:
                hit_chunks.append(chunk_id)

    matched_count = sum(1 for x in evidence_hit if x)
    hit = matched_count > 0
    recall = matched_count / len(evidences)
    relevant_hits = sum(1 for x in relevant_by_rank if x)
    precision = relevant_hits / len(sources) if sources else 0.0
    first_rank = next((idx + 1 for idx, rel in enumerate(relevant_by_rank) if rel), None)
    mrr = (1.0 / first_rank) if first_rank else 0.0

    dcg = 0.0
    for idx, rel in enumerate(relevant_by_rank, start=1):
        if rel:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(matched_count, len(sources))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg else 0.0

    return {
        "gold_chunks": [
            f"{(e.get('doc_id') or '')}:{normalize(e.get('evidence_text') or '')[:64]}"
            for e in evidences
        ],
        "retrieved_chunks": [s.get("chunk_id") for s in sources],
        "hit_at_k": hit,
        "recall_at_k": round(recall, 4),
        "precision_at_k": round(precision, 4),
        "ndcg_at_k": round(ndcg, 4),
        "hit": hit,
        "hit_chunks": hit_chunks,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "mrr": round(mrr, 4),
        "ndcg": round(ndcg, 4),
    }


def retrieval_metrics(gold_ids: list[str], retrieved_ids: list[str]) -> dict[str, Any]:
    if not gold_ids:
        return {
            "gold_chunks": [],
            "retrieved_chunks": retrieved_ids,
            "hit": None,
            "recall": None,
            "precision": None,
            "mrr": None,
        }
    gold = set(gold_ids)
    retrieved = [chunk_id for chunk_id in retrieved_ids if chunk_id]
    hits = [chunk_id for chunk_id in retrieved if chunk_id in gold]
    first_rank = next((idx + 1 for idx, chunk_id in enumerate(retrieved) if chunk_id in gold), None)
    return {
        "gold_chunks": gold_ids,
        "retrieved_chunks": retrieved,
        "hit": bool(hits),
        "hit_chunks": list(dict.fromkeys(hits)),
        "recall": round(len(set(hits)) / len(gold), 4),
        "precision": round(len(hits) / len(retrieved), 4) if retrieved else 0.0,
        "mrr": round(1.0 / first_rank, 4) if first_rank else 0.0,
    }


def retrieval_metrics_at_k(gold_ids: list[str], retrieved_ids: list[str], top_k: int) -> dict[str, Any]:
    k = max(0, int(top_k))
    if not gold_ids:
        return {
            "gold_chunks": [],
            "retrieved_chunks": [chunk_id for chunk_id in retrieved_ids if chunk_id][:k],
            "hit_at_k": None,
            "recall_at_k": None,
            "precision_at_k": None,
            "mrr": None,
            "ndcg_at_k": None,
        }
    gold = set(gold_ids)
    retrieved = [chunk_id for chunk_id in retrieved_ids if chunk_id][:k]
    hits = [chunk_id for chunk_id in retrieved if chunk_id in gold]
    first_rank = next((idx + 1 for idx, chunk_id in enumerate(retrieved) if chunk_id in gold), None)

    dcg = 0.0
    for idx, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in gold:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gold), len(retrieved))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))

    recall_at_k = round(len(set(hits)) / len(gold), 4)
    precision_at_k = round(len(hits) / len(retrieved), 4) if retrieved else 0.0
    mrr = round(1.0 / first_rank, 4) if first_rank else 0.0
    ndcg_at_k = round(dcg / idcg, 4) if idcg else 0.0
    hit_at_k = bool(hits)
    return {
        "gold_chunks": gold_ids,
        "retrieved_chunks": retrieved,
        "hit_at_k": hit_at_k,
        "recall_at_k": recall_at_k,
        "precision_at_k": precision_at_k,
        "mrr": mrr,
        "ndcg_at_k": ndcg_at_k,
        # 为了兼容旧字段，也同时输出无后缀版本
        "hit": hit_at_k,
        "recall": recall_at_k,
        "precision": precision_at_k,
        "ndcg": ndcg_at_k,
        "hit_chunks": list(dict.fromkeys(hits)),
    }


def _extract_chunk_id(doc: Any) -> str:
    metadata = getattr(doc, "metadata", {}) or {}
    return str(metadata.get("chunk_id") or metadata.get("id") or "").strip()


def _doc_score_payload(doc: Any) -> dict[str, Any]:
    metadata = getattr(doc, "metadata", {}) or {}
    vector_score = float(metadata.get("vector_score", 0.0) or 0.0)
    keyword_score = float(metadata.get("keyword_score", 0.0) or 0.0)
    rrf_score = float(metadata.get("rrf_score", 0.0) or 0.0)
    rerank_score = float(metadata.get("rerank_score", 0.0) or 0.0)
    return {
        "vector_score": round(vector_score, 6),
        "keyword_score": round(keyword_score, 6),
        "rrf_score": round(rrf_score, 6),
        "rerank_score": round(rerank_score, 6),
        "retrieval_type": metadata.get("retrieval_type"),
    }


def _docs_to_sources(docs: list[Any], top_k: int) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for rank, doc in enumerate(docs[: max(0, int(top_k))], start=1):
        metadata = getattr(doc, "metadata", {}) or {}
        chunk_id = _extract_chunk_id(doc)
        if not chunk_id:
            continue
        scores = _doc_score_payload(doc)
        sources.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "doc_id": metadata.get("doc_id"),
                "doc_name": metadata.get("doc_name"),
                "chunk_level": metadata.get("chunk_level"),
                "content": getattr(doc, "page_content", "") or "",
                **scores,
            }
        )
    return sources


def _is_child_chunk_id(chunk_id: str) -> bool:
    cid = (chunk_id or "").strip()
    if not cid:
        return False
    if cid.endswith("_c") or cid.endswith("-c"):
        return True
    return bool(re.search(r"_c\d+$", cid))


def _source_is_child(source: dict[str, Any]) -> bool:
    level = str(source.get("chunk_level") or "").strip().lower()
    if level:
        return level == "child"
    chunk_id = str(source.get("chunk_id") or "").strip()
    return _is_child_chunk_id(chunk_id)


def _sources_to_eval_chunk_ids(
    sources: list[dict[str, Any]], *, child_only: bool
) -> list[str]:
    ids = []
    for source in sources or []:
        chunk_id = source.get("chunk_id")
        if not chunk_id:
            continue
        if child_only and not _source_is_child(source):
            continue
        ids.append(chunk_id)
    return ids


def _retrieve_docs_by_mode(
    *,
    collection_name: str,
    query: str,
    mode: str,
    top_k: int,
    vector_threshold: float,
    vector_weight: float,
    keyword_threshold: float,
    rerank: bool,
) -> list[Any]:
    retrieval_service = _runtime_dependencies()["retrieval_service"]
    if mode == "vector":
        return retrieval_service.vector_search(
            collection_name=collection_name,
            query=query,
            top_k=top_k,
            score_threshold=vector_threshold,
            rerank=rerank,
        )
    if mode == "keyword":
        return retrieval_service.keyword_search(
            collection_name=collection_name,
            query=query,
            top_k=top_k,
            score_threshold=keyword_threshold,
            rerank=rerank,
        )
    return retrieval_service.hybrid_search(
        collection_name=collection_name,
        query=query,
        top_k=top_k,
        vector_weight=vector_weight,
        vector_threshold=vector_threshold,
        keyword_threshold=keyword_threshold,
    )


def _evaluate_single_retrieval(
    *,
    item: dict[str, Any],
    docs: list[Any],
    top_k: int,
    child_only: bool,
    match_protocol: str,
    lexical_threshold: float,
    semantic_threshold: float,
    semantic_matcher: EvidenceSemanticMatcher | None,
) -> dict[str, Any]:
    sources = _docs_to_sources(docs, top_k)
    if match_protocol == "evidence_text":
        eval_sources = sources
        if child_only:
            eval_sources = [s for s in sources if _source_is_child(s)]
        metric_payload = retrieval_metrics_by_evidence(
            gold_evidences(item),
            eval_sources,
            lexical_threshold=lexical_threshold,
            semantic_threshold=semantic_threshold,
            semantic_matcher=semantic_matcher,
        )
        retrieved_ids = [s.get("chunk_id") for s in eval_sources if s.get("chunk_id")]
    else:
        retrieved_ids = _sources_to_eval_chunk_ids(sources, child_only=child_only)
        metric_payload = retrieval_metrics_at_k(gold_chunk_ids(item), retrieved_ids, top_k)
    return {
        "retrieved_chunk_ids": retrieved_ids,
        "sources": sources,
        "metrics": metric_payload,
    }


def run_retriever_only_eval(dataset: list[dict], args: argparse.Namespace) -> dict[str, Any]:
    retrieval_service = _runtime_dependencies()["retrieval_service"]
    collection_name = f"kb_{args.kb_id}"
    per_item: list[dict[str, Any]] = []
    method_names = ["vector", "keyword", "hybrid", "agentic_first", "agentic_final"]
    method_metrics: dict[str, list[dict[str, Any]]] = {name: [] for name in method_names}
    evidence_matcher = (
        EvidenceSemanticMatcher(args.evidence_semantic_model)
        if args.match_protocol == "evidence_text"
        else None
    )

    for idx, item in enumerate(dataset, start=1):
        question = item.get("question", "")
        answerability = item.get("answerability")
        gold_ids = gold_chunk_ids(item)
        print(f"[{idx}/{len(dataset)}] {item.get('id')} {question}")

        vector_docs = _retrieve_docs_by_mode(
            collection_name=collection_name,
            query=question,
            mode="vector",
            top_k=args.top_k,
            vector_threshold=args.vector_threshold,
            vector_weight=args.vector_weight,
            keyword_threshold=args.keyword_threshold,
            rerank=args.rerank,
        )
        keyword_docs = _retrieve_docs_by_mode(
            collection_name=collection_name,
            query=question,
            mode="keyword",
            top_k=args.top_k,
            vector_threshold=args.vector_threshold,
            vector_weight=args.vector_weight,
            keyword_threshold=args.keyword_threshold,
            rerank=args.rerank,
        )
        hybrid_docs = _retrieve_docs_by_mode(
            collection_name=collection_name,
            query=question,
            mode="hybrid",
            top_k=args.top_k,
            vector_threshold=args.vector_threshold,
            vector_weight=args.vector_weight,
            keyword_threshold=args.keyword_threshold,
            rerank=args.rerank,
        )

        # 纯检索评估不调用 LLM：agentic 首轮由问题路由后的首轮召回表示。
        agentic_profile = retrieval_service.build_retrieval_profile(
            query=question,
            requested_mode="agentic",
            top_k=args.top_k,
            vector_threshold=args.vector_threshold,
            vector_weight=args.vector_weight,
            keyword_threshold=args.keyword_threshold,
        )
        agentic_mode = agentic_profile.get("effective_mode", "hybrid")
        agentic_first_docs = _retrieve_docs_by_mode(
            collection_name=collection_name,
            query=question,
            mode=agentic_mode,
            top_k=int(agentic_profile.get("top_k", args.top_k)),
            vector_threshold=float(agentic_profile.get("vector_threshold", args.vector_threshold)),
            vector_weight=float(agentic_profile.get("vector_weight", args.vector_weight)),
            keyword_threshold=float(agentic_profile.get("keyword_threshold", args.keyword_threshold)),
            rerank=args.rerank,
        )
        # 无 LLM 时无法生成反思补检索查询，final 退化为首轮结果。
        agentic_final_docs = list(agentic_first_docs)

        row_methods = {
            "vector": _evaluate_single_retrieval(
                item=item,
                docs=vector_docs,
                top_k=args.top_k,
                child_only=args.eval_child_only,
                match_protocol=args.match_protocol,
                lexical_threshold=args.evidence_lexical_threshold,
                semantic_threshold=args.evidence_semantic_threshold,
                semantic_matcher=evidence_matcher,
            ),
            "keyword": _evaluate_single_retrieval(
                item=item,
                docs=keyword_docs,
                top_k=args.top_k,
                child_only=args.eval_child_only,
                match_protocol=args.match_protocol,
                lexical_threshold=args.evidence_lexical_threshold,
                semantic_threshold=args.evidence_semantic_threshold,
                semantic_matcher=evidence_matcher,
            ),
            "hybrid": _evaluate_single_retrieval(
                item=item,
                docs=hybrid_docs,
                top_k=args.top_k,
                child_only=args.eval_child_only,
                match_protocol=args.match_protocol,
                lexical_threshold=args.evidence_lexical_threshold,
                semantic_threshold=args.evidence_semantic_threshold,
                semantic_matcher=evidence_matcher,
            ),
            "agentic_first": _evaluate_single_retrieval(
                item=item,
                docs=agentic_first_docs,
                top_k=int(agentic_profile.get("top_k", args.top_k)),
                child_only=args.eval_child_only,
                match_protocol=args.match_protocol,
                lexical_threshold=args.evidence_lexical_threshold,
                semantic_threshold=args.evidence_semantic_threshold,
                semantic_matcher=evidence_matcher,
            ),
            "agentic_final": _evaluate_single_retrieval(
                item=item,
                docs=agentic_final_docs,
                top_k=int(agentic_profile.get("top_k", args.top_k)),
                child_only=args.eval_child_only,
                match_protocol=args.match_protocol,
                lexical_threshold=args.evidence_lexical_threshold,
                semantic_threshold=args.evidence_semantic_threshold,
                semantic_matcher=evidence_matcher,
            ),
        }

        for method_name, method_result in row_methods.items():
            metrics = method_result.get("metrics") or {}
            if answerability == "answerable" and metrics.get("recall_at_k") is not None:
                method_metrics[method_name].append(metrics)

        per_item.append(
            {
                "id": item.get("id"),
                "category": item.get("category"),
                "answerability": answerability,
                "question": question,
                "gold_chunk_ids": gold_ids,
                "agentic_profile": agentic_profile,
                "agentic_final_strategy": "same_as_first_round_without_llm",
                "methods": row_methods,
            }
        )

        print(
            "  -> "
            f"vector_hit@k={row_methods['vector']['metrics'].get('hit_at_k')} "
            f"keyword_hit@k={row_methods['keyword']['metrics'].get('hit_at_k')} "
            f"hybrid_hit@k={row_methods['hybrid']['metrics'].get('hit_at_k')} "
            f"agentic_final_hit@k={row_methods['agentic_final']['metrics'].get('hit_at_k')}"
        )

    summary_methods: dict[str, dict[str, Any]] = {}
    for method_name in method_names:
        rows = method_metrics[method_name]
        summary_methods[method_name] = {
            "count": len(rows),
            "hit_rate_at_k": mean([1.0 if row.get("hit_at_k") else 0.0 for row in rows]),
            "avg_recall_at_k": mean([row.get("recall_at_k") for row in rows]),
            "avg_precision_at_k": mean([row.get("precision_at_k") for row in rows]),
            "avg_mrr": mean([row.get("mrr") for row in rows]),
            "avg_ndcg_at_k": mean([row.get("ndcg_at_k") for row in rows]),
        }

    return {
        "meta": {
            "mode": "retriever_only",
            "dataset": args.dataset,
            "kb_id": args.kb_id,
            "collection": collection_name,
            "eval_child_only": bool(args.eval_child_only),
            "top_k": args.top_k,
            "vector_threshold": args.vector_threshold,
            "keyword_threshold": args.keyword_threshold,
            "vector_weight": args.vector_weight,
            "rerank": args.rerank,
            "match_protocol": args.match_protocol,
        },
        "summary": {
            "sample_size": len(per_item),
            "answerable_count": sum(1 for row in per_item if row.get("answerability") == "answerable"),
            "methods": summary_methods,
        },
        "results": per_item,
    }


def ask_once(
    *,
    kb_id: str,
    question: str,
    retrieval_mode: str,
    top_k: int,
    vector_threshold: float,
    vector_weight: float,
    keyword_threshold: float,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    chat_service = _runtime_dependencies()["chat_service"]
    answer = ""
    sources: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {}
    for chunk in chat_service.ask_stream(
        kb_id=kb_id,
        question=question,
        retrieval_mode=retrieval_mode,
        top_k=top_k,
        vector_threshold=vector_threshold,
        vector_weight=vector_weight,
        keyword_threshold=keyword_threshold,
    ):
        if chunk.get("type") == "content":
            answer += chunk.get("content", "")
        elif chunk.get("type") == "done":
            sources = chunk.get("sources", []) or []
            metadata = chunk.get("metadata", {}) or {}
    return answer.strip(), sources, metadata


def evaluate_claims(
    item: dict,
    answer: str,
    semantic_scorer: SemanticScorer,
    lexical_weight: float,
    semantic_weight: float,
    claim_threshold: float,
) -> dict[str, Any]:
    claims = item.get("expected_claims") or []
    total_weight = lexical_weight + semantic_weight
    lw = lexical_weight / total_weight if total_weight > 0 else 0.4
    sw = semantic_weight / total_weight if total_weight > 0 else 0.6

    rows = []
    for claim in claims:
        text = claim.get("claim", "")
        lexical = lexical_score(text, answer)
        semantic = semantic_scorer.score(text, answer)
        combined = lw * lexical + sw * semantic
        rows.append(
            {
                "claim_id": claim.get("claim_id"),
                "claim": text,
                "importance": claim.get("importance", "core"),
                "lexical_score": round(lexical, 4),
                "semantic_score": round(semantic, 4),
                "combined_score": round(combined, 4),
                "covered": combined >= claim_threshold,
            }
        )

    core_rows = [row for row in rows if row.get("importance") == "core"]
    covered = sum(1 for row in rows if row["covered"])
    core_covered = sum(1 for row in core_rows if row["covered"])
    return {
        "claim_rows": rows,
        "claim_recall": round(covered / len(rows), 4) if rows else None,
        "core_claim_recall": round(core_covered / len(core_rows), 4) if core_rows else None,
        "covered_claims": covered,
        "total_claims": len(rows),
        "missed_claims": [row["claim"] for row in rows if not row["covered"]],
    }


def failure_modes(item: dict, retrieval: dict, answer_eval: dict, missed_claims: list[str]) -> list[str]:
    modes = []
    if item.get("answerability") == "unanswerable":
        if not answer_eval.get("abstained"):
            modes.append("should_abstain_but_answered")
        return modes

    if retrieval.get("hit") is False:
        modes.append("retrieval_miss")
    if retrieval.get("hit") and retrieval.get("precision") is not None and retrieval.get("precision") < 0.4:
        modes.append("context_noise")
    if missed_claims:
        modes.append("answered_but_incomplete")
    quality = answer_eval.get("quality") or {}
    if quality.get("groundedness", 100) < 65:
        modes.append("low_groundedness")
    if quality.get("correctness", 100) < 60:
        modes.append("low_correctness")
    return modes


def evaluate_item(
    item: dict,
    *,
    kb_id: str,
    args: argparse.Namespace,
    semantic_scorer: SemanticScorer,
    evidence_matcher: EvidenceSemanticMatcher | None = None,
    judge_evaluator: Any | None = None,
) -> EvalItemResult:
    answer_evaluator_service = _runtime_dependencies()["answer_evaluator_service"]
    question = item.get("question", "")
    started = time.time()
    answer, sources, metadata = ask_once(
        kb_id=kb_id,
        question=question,
        retrieval_mode=args.retrieval_mode,
        top_k=args.top_k,
        vector_threshold=args.vector_threshold,
        vector_weight=args.vector_weight,
        keyword_threshold=args.keyword_threshold,
    )
    latency = time.time() - started

    if args.match_protocol == "evidence_text":
        eval_sources = list(sources or [])
        if args.eval_child_only:
            eval_sources = [s for s in eval_sources if _source_is_child(s)]
        retrieval = retrieval_metrics_by_evidence(
            gold_evidences(item),
            eval_sources,
            lexical_threshold=args.evidence_lexical_threshold,
            semantic_threshold=args.evidence_semantic_threshold,
            semantic_matcher=evidence_matcher,
        )
    else:
        retrieved_ids = _sources_to_eval_chunk_ids(
            sources, child_only=bool(args.eval_child_only)
        )
        retrieval = retrieval_metrics(gold_chunk_ids(item), retrieved_ids)
    base_eval = answer_evaluator_service.evaluate_answer(
        question=question,
        answer=answer,
        sources=sources,
        mode=args.retrieval_mode,
    )

    if item.get("answerability") == "unanswerable":
        abstained = answer_evaluator_service._is_abstention_answer(answer)
        answer_eval = {
            **base_eval,
            "abstained": abstained,
            "abstention_correct": bool(abstained),
            "claim_recall": None,
            "core_claim_recall": None,
            "claim_rows": [],
        }
        missed_claims: list[str] = []
    else:
        claim_eval = evaluate_claims(
            item=item,
            answer=answer,
            semantic_scorer=semantic_scorer,
            lexical_weight=args.lexical_weight,
            semantic_weight=args.semantic_weight,
            claim_threshold=args.claim_threshold,
        )
        answer_eval = {**base_eval, **claim_eval}
        missed_claims = claim_eval["missed_claims"]

    judge_eval = (
        judge_evaluator.evaluate(
            question=question,
            answer=answer,
            sources=sources,
        )
        if judge_evaluator
        else _disabled_judge_evaluation(args.judge_threshold)
    )
    modes = failure_modes(item, retrieval, answer_eval, missed_claims)
    if judge_eval.get("enabled") and not judge_eval.get("passed"):
        modes.append("judge_rejected")
    return EvalItemResult(
        id=item.get("id", ""),
        category=item.get("category", ""),
        question=question,
        answerability=item.get("answerability", ""),
        answer=answer,
        retrieved_chunks=int(metadata.get("retrieved_chunks", len(sources)) or len(sources)),
        latency_seconds=round(latency, 2),
        retrieval=retrieval,
        answer_eval=answer_eval,
        judge_eval=judge_eval,
        missed_claims=missed_claims,
        failure_modes=modes,
        sources=sources,
    )


def mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def summarize(results: list[EvalItemResult]) -> dict[str, Any]:
    answerable = [r for r in results if r.answerability == "answerable"]
    unanswerable = [r for r in results if r.answerability == "unanswerable"]
    retrieval_with_gold = [r for r in answerable if r.retrieval.get("recall") is not None]
    judge_rows = [
        {
            "answerability": r.answerability,
            "judge_eval": r.judge_eval,
        }
        for r in results
    ]
    judge_enabled = any((row.get("judge_eval") or {}).get("enabled") for row in judge_rows)
    failure_counter = {}
    for result in results:
        for mode in result.failure_modes:
            failure_counter[mode] = failure_counter.get(mode, 0) + 1

    if judge_enabled:
        judge_summary = _judge_dependencies()["summarize_judge_evaluations"](judge_rows)
    else:
        judge_summary = {
            "enabled": False,
            "count": 0,
            "avg_score": None,
            "pass_rate": None,
            "answerable_pass_rate": None,
            "unanswerable_pass_rate": None,
        }

    return {
        "sample_size": len(results),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "avg_latency_seconds": mean([r.latency_seconds for r in results]),
        "retrieval": {
            "hit_rate": mean([1.0 if r.retrieval.get("hit") else 0.0 for r in retrieval_with_gold]),
            "avg_recall": mean([r.retrieval.get("recall") for r in retrieval_with_gold]),
            "avg_precision": mean([r.retrieval.get("precision") for r in retrieval_with_gold]),
            "avg_mrr": mean([r.retrieval.get("mrr") for r in retrieval_with_gold]),
        },
        "answer": {
            "avg_claim_recall": mean([r.answer_eval.get("claim_recall") for r in answerable]),
            "avg_core_claim_recall": mean([r.answer_eval.get("core_claim_recall") for r in answerable]),
            "avg_final_score": mean([r.answer_eval.get("final_score") for r in answerable]),
            "avg_groundedness": mean(
                [(r.answer_eval.get("quality") or {}).get("groundedness") for r in answerable]
            ),
            "avg_correctness": mean(
                [(r.answer_eval.get("quality") or {}).get("correctness") for r in answerable]
            ),
        },
        "unanswerable": {
            "abstention_accuracy": mean(
                [1.0 if r.answer_eval.get("abstention_correct") else 0.0 for r in unanswerable]
            )
        },
        "judge": judge_summary,
        "failure_modes": failure_counter,
    }


def run(args: argparse.Namespace) -> int:
    runtime = _runtime_dependencies()
    create_app = runtime["create_app"]
    db_session = runtime["db_session"]
    Knowledgebase = runtime["Knowledgebase"]
    Document = runtime["Document"]
    dataset_path = Path(args.dataset)
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if args.limit > 0:
        dataset = dataset[: args.limit]

    app = create_app()
    with app.app_context():
        with db_session() as session:
            kb = session.query(Knowledgebase).filter_by(id=args.kb_id).first()
            if not kb:
                raise ValueError(f"Knowledge base not found: {args.kb_id}")
            docs = session.query(Document).filter_by(kb_id=args.kb_id).all()
            chunks = sum((doc.chunk_count or 0) for doc in docs if doc.status == "completed")
            if chunks <= 0:
                raise ValueError(f"Knowledge base has no completed chunks: {args.kb_id}")
            print(f"Using KB: id={kb.id}, name={kb.name}, completed_chunks={chunks}")

        if args.retriever_only:
            report = run_retriever_only_eval(dataset, args)
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print("\n=== Retrieval-Only Evaluation Summary ===")
            print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
            print(f"Report written to: {output_path}")
            return 0

        semantic_scorer = SemanticScorer(args.semantic_model)
        evidence_matcher = (
            EvidenceSemanticMatcher(args.evidence_semantic_model)
            if args.match_protocol == "evidence_text"
            else None
        )
        judge_evaluator = (
            _judge_dependencies()["CrossEncoderJudgeEvaluator"](
                model_path=args.judge_model_dir,
                threshold=args.judge_threshold,
            )
            if args.judge_model_dir
            else None
        )
        results: list[EvalItemResult] = []
        for idx, item in enumerate(dataset, start=1):
            print(f"[{idx}/{len(dataset)}] {item.get('id')} {item.get('question')}")
            try:
                result = evaluate_item(
                    item,
                    kb_id=args.kb_id,
                    args=args,
                    semantic_scorer=semantic_scorer,
                    evidence_matcher=evidence_matcher,
                    judge_evaluator=judge_evaluator,
                )
                results.append(result)
                print(
                    "  -> "
                    f"retrieval_recall={result.retrieval.get('recall')} "
                    f"claim_recall={result.answer_eval.get('claim_recall')} "
                    f"judge_score={result.judge_eval.get('score')} "
                    f"judge_pass={result.judge_eval.get('passed')} "
                    f"abstained={result.answer_eval.get('abstained')} "
                    f"latency={result.latency_seconds}s "
                    f"failures={result.failure_modes}"
                )
            except Exception as exc:
                print(f"  !! failed: {exc}")
                raise

    report = {
        "meta": {
            "dataset": str(dataset_path),
            "kb_id": args.kb_id,
            "retriever_only": args.retriever_only,
            "eval_child_only": bool(args.eval_child_only),
            "retrieval_mode": args.retrieval_mode,
            "top_k": args.top_k,
            "vector_threshold": args.vector_threshold,
            "vector_weight": args.vector_weight,
            "keyword_threshold": args.keyword_threshold,
            "rerank": args.rerank,
            "match_protocol": args.match_protocol,
            "evidence_lexical_threshold": args.evidence_lexical_threshold,
            "evidence_semantic_threshold": args.evidence_semantic_threshold,
            "evidence_semantic_model": args.evidence_semantic_model,
            "claim_threshold": args.claim_threshold,
            "lexical_weight": args.lexical_weight,
            "semantic_weight": args.semantic_weight,
            "semantic_model": args.semantic_model,
            "judge_model_dir": args.judge_model_dir,
            "judge_threshold": args.judge_threshold,
        },
        "summary": summarize(results),
        "results": [
            {
                "id": r.id,
                "category": r.category,
                "question": r.question,
                "answerability": r.answerability,
                "retrieved_chunks": r.retrieved_chunks,
                "latency_seconds": r.latency_seconds,
                "retrieval": r.retrieval,
                "answer_eval": r.answer_eval,
                "judge_eval": r.judge_eval,
                "missed_claims": r.missed_claims,
                "failure_modes": r.failure_modes,
                "answer": r.answer,
                "sources": r.sources,
            }
            for r in results
        ],
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== Evaluation Summary ===")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Report written to: {output_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run eval_dataset_v2 against RAG pipeline")
    parser.add_argument("--dataset", default="eval_dataset_v2.json")
    parser.add_argument("--kb-id", required=True)
    parser.add_argument("--retriever-only", action="store_true")
    parser.add_argument(
        "--retrieval-mode",
        default="hybrid",
        choices=["vector", "keyword", "hybrid", "agentic"],
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--vector-threshold", type=float, default=0.2)
    parser.add_argument("--vector-weight", type=float, default=0.5)
    parser.add_argument("--keyword-threshold", type=float, default=0.5)
    parser.add_argument(
        "--match-protocol",
        default="chunk_id",
        choices=["chunk_id", "evidence_text"],
        help="chunk_id keeps legacy exact-id matching; evidence_text uses doc_id+evidence_text alignment",
    )
    parser.add_argument(
        "--evidence-lexical-threshold",
        type=float,
        default=0.7,
        help="lexical recall threshold when match-protocol=evidence_text",
    )
    parser.add_argument(
        "--evidence-semantic-threshold",
        type=float,
        default=0.82,
        help="semantic similarity threshold when match-protocol=evidence_text",
    )
    parser.add_argument(
        "--evidence-semantic-model",
        default="BAAI/bge-m3",
        help="embedding model for evidence semantic matching",
    )
    parser.add_argument("--claim-threshold", type=float, default=0.5)
    parser.add_argument("--lexical-weight", type=float, default=0.3)
    parser.add_argument("--semantic-weight", type=float, default=0.7)
    parser.add_argument("--semantic-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--judge-model-dir", default=None)
    parser.add_argument("--judge-threshold", type=float, default=0.5)
    parser.add_argument("--rerank", dest="rerank", action="store_true")
    parser.add_argument("--no-rerank", dest="rerank", action="store_false")
    parser.add_argument("--eval-child-only", dest="eval_child_only", action="store_true")
    parser.add_argument(
        "--eval-mixed-chunks", dest="eval_child_only", action="store_false"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default="logs/eval_report_v2.json")
    parser.set_defaults(rerank=True, eval_child_only=True)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))

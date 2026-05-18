#!/usr/bin/env python3
import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sentence_transformers import SentenceTransformer, util

from app import create_app
from app.services.chat_service import chat_service
from app.utils.db import db_session
from app.models.knowledgebase import Knowledgebase
from app.models.document import Document


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def token_set(text: str) -> set[str]:
    return set(TOKEN_RE.findall(normalize(text)))


def lexical_score(expected: str, answer: str) -> float:
    e = normalize(expected)
    a = normalize(answer)
    if not e or not a:
        return 0.0
    if e in a:
        return 1.0

    et = token_set(expected)
    at = token_set(answer)
    if not et or not at:
        return 0.0

    inter = len(et & at)
    recall = inter / len(et)
    precision = inter / len(at)
    if recall + precision == 0:
        return 0.0
    return 2 * recall * precision / (recall + precision)


class SemanticScorer:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def score(self, expected: str, answer: str) -> float:
        e = (expected or "").strip()
        a = (answer or "").strip()
        if not e or not a:
            return 0.0
        emb = self.model.encode([e, a], convert_to_tensor=True)
        sim = util.cos_sim(emb[0], emb[1]).item()
        return max(0.0, min(1.0, float((sim + 1.0) / 2.0)))


@dataclass
class EvalResult:
    qid: str
    category: str
    question: str
    answer: str
    retrieved_chunks: int
    coverage: float
    hit_points: int
    total_points: int
    lexical_scores: List[float]
    semantic_scores: List[float]
    combined_scores: List[float]
    missed_points: List[str]


def ask_once(
    kb_id: str,
    question: str,
    retrieval_mode: str,
    top_k: int,
    vector_threshold: float,
    vector_weight: float,
    keyword_threshold: float,
) -> Tuple[str, int]:
    full_answer = ""
    retrieved_chunks = 0

    for chunk in chat_service.ask_stream(
        kb_id=kb_id,
        question=question,
        retrieval_mode=retrieval_mode,
        top_k=top_k,
        vector_threshold=vector_threshold,
        vector_weight=vector_weight,
        keyword_threshold=keyword_threshold,
    ):
        t = chunk.get("type")
        if t == "content":
            full_answer += chunk.get("content", "")
        elif t == "done":
            retrieved_chunks = int(chunk.get("metadata", {}).get("retrieved_chunks", 0) or 0)

    return full_answer.strip(), retrieved_chunks


def evaluate_item(
    item: dict,
    answer: str,
    retrieved_chunks: int,
    hit_threshold: float,
    lexical_weight: float,
    semantic_weight: float,
    semantic_scorer: SemanticScorer,
) -> EvalResult:
    points = item.get("expected_points", [])
    lex_scores = [lexical_score(p, answer) for p in points]
    sem_scores = [semantic_scorer.score(p, answer) for p in points]

    total_weight = lexical_weight + semantic_weight
    lw = lexical_weight / total_weight if total_weight > 0 else 0.5
    sw = semantic_weight / total_weight if total_weight > 0 else 0.5

    combined = [lw * l + sw * s for l, s in zip(lex_scores, sem_scores)]
    hits = sum(1 for s in combined if s >= hit_threshold)
    coverage = (hits / len(points) * 100.0) if points else 0.0
    missed_points = [p for p, s in zip(points, combined) if s < hit_threshold]

    return EvalResult(
        qid=item.get("id", ""),
        category=item.get("category", ""),
        question=item.get("question", ""),
        answer=answer,
        retrieved_chunks=retrieved_chunks,
        coverage=round(coverage, 2),
        hit_points=hits,
        total_points=len(points),
        lexical_scores=[round(s, 4) for s in lex_scores],
        semantic_scores=[round(s, 4) for s in sem_scores],
        combined_scores=[round(s, 4) for s in combined],
        missed_points=missed_points,
    )


def run(args: argparse.Namespace) -> int:
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with dataset_path.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    if args.limit > 0:
        dataset = dataset[: args.limit]

    app = create_app()
    results: List[EvalResult] = []
    started = time.time()

    with app.app_context():
        with db_session() as s:
            kb = s.query(Knowledgebase).filter_by(id=args.kb_id).first()
            if kb is None:
                same_name_kb = s.query(Knowledgebase).filter_by(name=str(args.kb_id)).first()
                if same_name_kb:
                    raise ValueError(
                        f"kb_id={args.kb_id} 未找到。你可能传了知识库名称；请改用真实ID: "
                        f"{same_name_kb.id} (name={same_name_kb.name})"
                    )
                raise ValueError(f"kb_id={args.kb_id} 未找到，请传入真实知识库ID。")
            docs = s.query(Document).filter_by(kb_id=args.kb_id).all()
            completed_docs = [d for d in docs if d.status == "completed"]
            total_chunks = sum((d.chunk_count or 0) for d in completed_docs)
            if total_chunks <= 0:
                raise ValueError(
                    f"kb_id={args.kb_id} 存在，但没有可用分块（completed文档chunk_count=0）。"
                )
            print(
                f"Using KB: id={kb.id}, name={kb.name}, "
                f"completed_docs={len(completed_docs)}, total_chunks={total_chunks}"
            )

        semantic_scorer = SemanticScorer(args.semantic_model)

        for idx, item in enumerate(dataset, start=1):
            qid = item.get("id", f"Q{idx:02d}")
            question = item.get("question", "")
            print(f"[{idx}/{len(dataset)}] {qid} evaluating...")

            t0 = time.time()
            answer, retrieved_chunks = ask_once(
                kb_id=args.kb_id,
                question=question,
                retrieval_mode=args.retrieval_mode,
                top_k=args.top_k,
                vector_threshold=args.vector_threshold,
                vector_weight=args.vector_weight,
                keyword_threshold=args.keyword_threshold,
            )
            result = evaluate_item(
                item=item,
                answer=answer,
                retrieved_chunks=retrieved_chunks,
                hit_threshold=args.hit_threshold,
                lexical_weight=args.lexical_weight,
                semantic_weight=args.semantic_weight,
                semantic_scorer=semantic_scorer,
            )
            results.append(result)
            elapsed = time.time() - t0
            print(
                f"  -> coverage={result.coverage:.2f}% "
                f"({result.hit_points}/{result.total_points}), "
                f"retrieved_chunks={result.retrieved_chunks}, {elapsed:.2f}s"
            )

    coverages = [r.coverage for r in results]
    mean_coverage = round(statistics.mean(coverages), 2) if coverages else 0.0
    median_coverage = round(statistics.median(coverages), 2) if coverages else 0.0
    min_coverage = round(min(coverages), 2) if coverages else 0.0
    max_coverage = round(max(coverages), 2) if coverages else 0.0

    report = {
        "meta": {
            "dataset": str(dataset_path),
            "kb_id": args.kb_id,
            "retrieval_mode": args.retrieval_mode,
            "top_k": args.top_k,
            "vector_threshold": args.vector_threshold,
            "vector_weight": args.vector_weight,
            "keyword_threshold": args.keyword_threshold,
            "hit_threshold": args.hit_threshold,
            "lexical_weight": args.lexical_weight,
            "semantic_weight": args.semantic_weight,
            "semantic_model": args.semantic_model,
            "sample_size": len(results),
            "elapsed_seconds": round(time.time() - started, 2),
        },
        "summary": {
            "avg_coverage": mean_coverage,
            "median_coverage": median_coverage,
            "min_coverage": min_coverage,
            "max_coverage": max_coverage,
            "pass_rate_80": round(sum(1 for c in coverages if c >= 80) / len(coverages) * 100, 2)
            if coverages
            else 0.0,
        },
        "results": [
            {
                "id": r.qid,
                "category": r.category,
                "question": r.question,
                "coverage": r.coverage,
                "hit_points": r.hit_points,
                "total_points": r.total_points,
                "retrieved_chunks": r.retrieved_chunks,
                "lexical_scores": r.lexical_scores,
                "semantic_scores": r.semantic_scores,
                "combined_scores": r.combined_scores,
                "missed_points": r.missed_points,
                "answer": r.answer,
            }
            for r in results
        ],
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== Evaluation Summary ===")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Report written to: {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run eval dataset against RAG QA pipeline")
    p.add_argument("--dataset", default="eval_dataset.json", help="Path to evaluation dataset JSON")
    p.add_argument("--kb-id", required=True, help="Knowledge base id to evaluate")
    p.add_argument("--retrieval-mode", default="agentic", choices=["vector", "keyword", "hybrid", "agentic"], help="Retrieval mode (default: agentic for experiment showcase)")
    p.add_argument("--top-k", type=int, default=5, help="Top-k retrieval")
    p.add_argument("--vector-threshold", type=float, default=0.2)
    p.add_argument("--vector-weight", type=float, default=0.5)
    p.add_argument("--keyword-threshold", type=float, default=0.5)
    p.add_argument("--hit-threshold", type=float, default=0.5, help="Point-level threshold for a hit")
    p.add_argument("--lexical-weight", type=float, default=0.4, help="Weight of lexical score")
    p.add_argument("--semantic-weight", type=float, default=0.6, help="Weight of semantic score")
    p.add_argument("--semantic-model", default="sentence-transformers/all-MiniLM-L6-v2", help="SentenceTransformer model for semantic scoring")
    p.add_argument("--limit", type=int, default=0, help="Limit number of samples; 0 means all")
    p.add_argument("--output", default="logs/eval_report.json", help="Output report JSON path")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(run(args))

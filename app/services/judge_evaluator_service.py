from __future__ import annotations

from pathlib import Path
from typing import Any

from sentence_transformers.cross_encoder import CrossEncoder

from app.training.judge_dataset import format_cross_encoder_left_text


def build_evidence_text_from_sources(
    sources: list[dict[str, Any]] | None,
    *,
    max_sources: int = 5,
) -> str:
    texts: list[str] = []
    seen = set()

    for source in (sources or [])[: max(0, int(max_sources))]:
        text = (source.get("content") or "").strip()
        if text and text not in seen:
            seen.add(text)
            texts.append(text)

    return "\n\n".join(texts)


def disabled_judge_evaluation(threshold: float | None = None) -> dict[str, Any]:
    return {
        "enabled": False,
        "score": None,
        "passed": None,
        "threshold": threshold,
    }


def summarize_judge_evaluations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    enabled_rows = []
    for row in rows:
        judge_eval = row.get("judge_eval") or {}
        if not judge_eval.get("enabled"):
            continue
        score = judge_eval.get("score")
        passed = judge_eval.get("passed")
        if score is None or passed is None:
            continue
        enabled_rows.append(
            {
                "answerability": row.get("answerability"),
                "score": float(score),
                "passed": bool(passed),
            }
        )

    if not enabled_rows:
        return {
            "enabled": False,
            "count": 0,
            "avg_score": None,
            "pass_rate": None,
            "answerable_pass_rate": None,
            "unanswerable_pass_rate": None,
        }

    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    answerable = [row for row in enabled_rows if row.get("answerability") == "answerable"]
    unanswerable = [row for row in enabled_rows if row.get("answerability") == "unanswerable"]

    return {
        "enabled": True,
        "count": len(enabled_rows),
        "avg_score": mean([row["score"] for row in enabled_rows]),
        "pass_rate": mean([1.0 if row["passed"] else 0.0 for row in enabled_rows]),
        "answerable_pass_rate": mean(
            [1.0 if row["passed"] else 0.0 for row in answerable]
        ),
        "unanswerable_pass_rate": mean(
            [1.0 if row["passed"] else 0.0 for row in unanswerable]
        ),
    }


class CrossEncoderJudgeEvaluator:
    def __init__(
        self,
        *,
        model_path: str | Path,
        threshold: float = 0.5,
        max_sources: int = 5,
        model: Any | None = None,
    ) -> None:
        self.model_path = str(model_path)
        self.threshold = float(threshold)
        self.max_sources = max(1, int(max_sources))
        self.model = model or CrossEncoder(self.model_path, num_labels=1)

    def evaluate(
        self,
        *,
        question: str,
        answer: str,
        sources: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        answer = (answer or "").strip()
        evidence = build_evidence_text_from_sources(sources, max_sources=self.max_sources)
        left_text = format_cross_encoder_left_text(question, evidence)

        if not answer:
            score = 0.0
        else:
            prediction = self.model.predict([[left_text, answer]])
            raw_score = prediction[0] if len(prediction) > 0 else 0.0
            score = float(raw_score)

        score = max(0.0, min(score, 1.0))
        return {
            "enabled": True,
            "score": round(score, 4),
            "passed": bool(score >= self.threshold),
            "threshold": self.threshold,
        }

import unittest

from app.services.judge_evaluator_service import (
    CrossEncoderJudgeEvaluator,
    build_evidence_text_from_sources,
    summarize_judge_evaluations,
)


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def predict(self, pairs):
        self.calls.append(pairs)
        return self.scores


class TestJudgeEvaluatorService(unittest.TestCase):
    def test_build_evidence_text_from_sources_prefers_unique_content(self):
        sources = [
            {"content": "alpha", "chunk_id": "c1"},
            {"content": "alpha", "chunk_id": "c2"},
            {"content": "beta", "chunk_id": "c3"},
        ]

        evidence = build_evidence_text_from_sources(sources, max_sources=3)

        self.assertEqual(evidence, "alpha\n\nbeta")

    def test_summarize_judge_evaluations_aggregates_enabled_rows(self):
        rows = [
            {
                "answerability": "answerable",
                "judge_eval": {"enabled": True, "score": 0.9, "passed": True},
            },
            {
                "answerability": "unanswerable",
                "judge_eval": {"enabled": True, "score": 0.1, "passed": False},
            },
            {
                "answerability": "answerable",
                "judge_eval": {"enabled": False, "score": None, "passed": None},
            },
        ]

        summary = summarize_judge_evaluations(rows)

        self.assertTrue(summary["enabled"])
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["avg_score"], 0.5)
        self.assertAlmostEqual(summary["pass_rate"], 0.5)
        self.assertAlmostEqual(summary["answerable_pass_rate"], 1.0)
        self.assertAlmostEqual(summary["unanswerable_pass_rate"], 0.0)

    def test_cross_encoder_judge_evaluator_scores_answer_against_evidence(self):
        model = FakeCrossEncoder([0.81])
        evaluator = CrossEncoderJudgeEvaluator(
            model_path="/tmp/fake-model",
            threshold=0.5,
            model=model,
        )

        result = evaluator.evaluate(
            question="What does Adaptive-RAG use to choose a retrieval strategy?",
            answer="It selects the strategy based on query complexity.",
            sources=[
                {"content": "Adaptive-RAG selects a retrieval strategy based on the query complexity."}
            ],
        )

        self.assertTrue(result["enabled"])
        self.assertAlmostEqual(result["score"], 0.81)
        self.assertTrue(result["passed"])
        self.assertEqual(result["threshold"], 0.5)
        self.assertEqual(len(model.calls), 1)
        self.assertIn("Question:", model.calls[0][0][0])
        self.assertEqual(
            model.calls[0][0][1],
            "It selects the strategy based on query complexity.",
        )


if __name__ == "__main__":
    unittest.main()

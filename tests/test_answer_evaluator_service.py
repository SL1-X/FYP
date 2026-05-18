import unittest

from app.services.answer_evaluator_service import AnswerEvaluatorService


class TestAnswerEvaluatorServiceTuning(unittest.TestCase):
    def setUp(self):
        self.service = AnswerEvaluatorService()

    def test_semantic_signal_added_for_paraphrase(self):
        question = "系统如何工作？"
        answer = "平台会并发执行两条问答链路，随后比较输出后给出结果。"
        sources = [
            {
                "content": "该系统采用双通道并行处理机制，先分别完成两路检索与生成，再进行结果比对与选择。"
            }
        ]

        result = self.service.evaluate_answer(
            question=question,
            answer=answer,
            sources=sources,
            mode="hybrid",
        )
        quality = result["quality"]
        self.assertIn("semantic_groundedness", quality)
        self.assertGreater(quality["semantic_groundedness"], 0.0)
        self.assertGreater(quality["groundedness"], 15.0)

    def test_unsupported_penalty_slope_reduced(self):
        self.assertAlmostEqual(self.service.unsupported_penalty_slope, 0.22, places=3)
        self.assertLess(self.service.unsupported_penalty_slope, 0.35)

    def test_high_confidence_requires_low_unsupported_claims(self):
        quality_good = {
            "groundedness": 85,
            "correctness": 85,
            "answerability": 90,
            "unsupported_claim_rate": 10,
        }
        quality_risky = {
            "groundedness": 90,
            "correctness": 90,
            "answerability": 90,
            "unsupported_claim_rate": 25,
        }
        self.assertTrue(self.service._is_high_confidence(85, True, quality_good))
        self.assertFalse(self.service._is_high_confidence(85, True, quality_risky))


if __name__ == "__main__":
    unittest.main()

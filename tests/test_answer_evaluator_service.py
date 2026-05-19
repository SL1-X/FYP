import unittest

from app.services.answer_evaluator_service import AnswerEvaluatorService


class TestAnswerEvaluatorServiceTuning(unittest.TestCase):
    def setUp(self):
        self.service = AnswerEvaluatorService()

    def test_semantic_signal_added_for_paraphrase(self):
        question = "How does the system work?"
        answer = "The platform runs two QA pipelines in parallel, compares their outputs, and then returns the selected result."
        sources = [
            {
                "content": "The system uses a dual-channel parallel processing mechanism: it completes retrieval and generation in two lanes, then compares and selects the result."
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

    def test_strict_profile_thresholds_are_harder_than_balanced(self):
        balanced = self.service._resolve_threshold_profile("balanced")
        accurate = self.service._resolve_threshold_profile("accurate")
        self.assertGreater(
            accurate["qualified_groundedness_threshold"],
            balanced["qualified_groundedness_threshold"],
        )
        self.assertGreater(
            accurate["qualified_correctness_threshold"],
            balanced["qualified_correctness_threshold"],
        )
        self.assertGreater(
            accurate["qualified_answerability_threshold"],
            balanced["qualified_answerability_threshold"],
        )
        self.assertGreater(
            accurate["high_confidence_score_threshold"],
            balanced["high_confidence_score_threshold"],
        )
        self.assertLess(
            accurate["high_confidence_unsupported_claim_rate_threshold"],
            balanced["high_confidence_unsupported_claim_rate_threshold"],
        )

    def test_same_quality_can_pass_balanced_but_fail_accurate(self):
        quality = {
            "groundedness": 68,
            "correctness": 64,
            "answerability": 55,
            "unsupported_claim_rate": 15,
        }
        balanced_profile = self.service._resolve_threshold_profile("balanced")
        accurate_profile = self.service._resolve_threshold_profile("accurate")
        self.assertTrue(self.service._is_qualified(quality, threshold_profile=balanced_profile))
        self.assertFalse(self.service._is_qualified(quality, threshold_profile=accurate_profile))


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path

from app.services.rag_service import RAGService


class TestRagServiceAccuracyPolicy(unittest.TestCase):
    def test_accurate_style_enables_strict_runtime_policy(self):
        service = RAGService.__new__(RAGService)
        policy = service._resolve_runtime_accuracy_policy("accurate")
        self.assertTrue(policy["accuracy_profile_applied"])
        self.assertEqual(policy["conf_threshold_override"], 88.0)
        self.assertEqual(policy["max_iters_override"], 3)
        self.assertEqual(policy["min_stop_threshold"], 88.0)
        self.assertTrue(policy["force_supplemental_when_below_threshold"])

    def test_non_accurate_style_keeps_default_runtime_policy(self):
        service = RAGService.__new__(RAGService)
        policy = service._resolve_runtime_accuracy_policy("balanced")
        self.assertFalse(policy["accuracy_profile_applied"])
        self.assertIsNone(policy["conf_threshold_override"])
        self.assertIsNone(policy["max_iters_override"])
        self.assertIsNone(policy["min_stop_threshold"])
        self.assertFalse(policy["force_supplemental_when_below_threshold"])

    def test_resolve_applied_thresholds_uses_eval_profile(self):
        service = RAGService.__new__(RAGService)
        thresholds = service._resolve_applied_thresholds(
            {
                "threshold_profile": {
                    "qualified_groundedness_threshold": 72,
                    "qualified_correctness_threshold": 68,
                    "qualified_answerability_threshold": 60,
                }
            }
        )
        self.assertEqual(thresholds["groundedness"], 72.0)
        self.assertEqual(thresholds["correctness"], 68.0)
        self.assertEqual(thresholds["answerability"], 60.0)

    def test_strict_accuracy_abstain_guard_exists(self):
        code = (Path(__file__).resolve().parents[1] / "app" / "services" / "rag_service.py").read_text(encoding="utf-8")
        self.assertIn('normalized_chat_style == "accurate"', code)
        self.assertIn("iter_count >= 3", code)
        self.assertIn("final_confidence < 88.0", code)
        self.assertIn("strict_accuracy_abstain", code)


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path


class TestChatStylePassthrough(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.chat_blueprint = (root / "app" / "blueprints" / "chat.py").read_text(
            encoding="utf-8"
        )
        cls.chat_service = (root / "app" / "services" / "chat_service.py").read_text(
            encoding="utf-8"
        )
        cls.rag_service = (root / "app" / "services" / "rag_service.py").read_text(
            encoding="utf-8"
        )

    def test_blueprint_parses_chat_style_with_default(self):
        code = self.chat_blueprint
        self.assertIn('raw_chat_style = str(data.get("chat_style") or "balanced").strip().lower()', code)
        self.assertIn('if raw_chat_style in {"balanced", "accurate", "creative", "compare"}', code)
        self.assertIn('else "balanced"', code)

    def test_blueprint_passes_chat_style_to_chat_service(self):
        code = self.chat_blueprint
        self.assertGreaterEqual(code.count("chat_style=chat_style"), 2)

    def test_chat_service_and_rag_service_accept_chat_style(self):
        self.assertIn('chat_style="balanced"', self.chat_service)
        self.assertIn("chat_style=chat_style", self.chat_service)
        self.assertIn('chat_style="balanced"', self.rag_service)

    def test_rag_service_exposes_accuracy_metadata(self):
        code = self.rag_service
        self.assertIn('"chat_style": normalized_chat_style', code)
        self.assertIn('"accuracy_profile_applied": accuracy_profile_applied', code)
        self.assertIn('"retrieval_metrics": {', code)
        self.assertIn('"execution_profile": {', code)
        self.assertIn('"quality_evaluation": {', code)
        self.assertIn('"confidence_score": confidence_score', code)
        self.assertIn('"supplemental_retrieval_triggered_label": "Yes" if supplemental_triggered else "No"', code)


if __name__ == "__main__":
    unittest.main()

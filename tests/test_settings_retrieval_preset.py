import re
import unittest
from pathlib import Path


class TestSettingsRetrievalPreset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.settings_template = (root / "app" / "templates" / "settings.html").read_text(
            encoding="utf-8"
        )

    def test_accurate_retrieval_preset_uses_strict_values(self):
        html = self.settings_template
        match = re.search(r"accurate:\s*\{([^{}]*)\}", html, re.S)
        self.assertIsNotNone(match)
        accurate_block = match.group(1)
        self.assertIn('retrieval_mode: "agentic"', accurate_block)
        self.assertIn("top_k: 14", accurate_block)
        self.assertIn("vector_threshold: 0.18", accurate_block)
        self.assertIn("keyword_threshold: 0.22", accurate_block)
        self.assertIn("vector_weight: 0.45", accurate_block)
        self.assertIn("严格准确率优先，证据不足时会拒答，响应可能较慢 (6-12s)。", accurate_block)


if __name__ == "__main__":
    unittest.main()

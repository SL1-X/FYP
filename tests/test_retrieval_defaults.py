import unittest

from app.models.settings import Settings
from app.services.settings_service import settings_service


class TestRetrievalDefaults(unittest.TestCase):
    def test_service_default_retrieval_settings_match_tuned_values(self):
        defaults = settings_service._get_default_settings()
        self.assertEqual(defaults["language"], "en")
        self.assertEqual(defaults["retrieval_mode"], "hybrid")
        self.assertEqual(defaults["top_k"], 15)
        self.assertAlmostEqual(defaults["vector_threshold"], 0.05, places=6)
        self.assertAlmostEqual(defaults["keyword_threshold"], 0.5, places=6)
        self.assertAlmostEqual(defaults["vector_weight"], 0.3, places=6)

    def test_model_column_defaults_match_service_defaults(self):
        self.assertEqual(Settings.language.default.arg, "en")
        self.assertEqual(Settings.retrieval_mode.default.arg, "hybrid")
        self.assertEqual(Settings.top_k.default.arg, 15)
        self.assertAlmostEqual(Settings.vector_threshold.default.arg, 0.05, places=6)
        self.assertAlmostEqual(Settings.keyword_threshold.default.arg, 0.5, places=6)
        self.assertAlmostEqual(Settings.vector_weight.default.arg, 0.3, places=6)


if __name__ == "__main__":
    unittest.main()

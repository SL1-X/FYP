import re
import unittest
from pathlib import Path


class TestChatUiStyleMapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        cls.chat_template = (root / "app" / "templates" / "chat.html").read_text(
            encoding="utf-8"
        )

    def test_right_settings_sidebar_removed(self):
        html = self.chat_template
        self.assertNotIn("chat-config-sidebar", html)
        self.assertNotIn("Model Settings", html)
        self.assertNotIn("autoSaveConfigToggle", html)
        self.assertNotIn('id="temperature"', html)
        self.assertNotIn('id="ragTemperature"', html)
        self.assertNotIn('id="retrievalPreset"', html)

    def test_compare_style_profile_uses_special_flag(self):
        html = self.chat_template
        match = re.search(r"compare:\s*\{([^{}]*)\}", html, re.S)
        self.assertIsNotNone(match)
        compare_block = match.group(1)
        self.assertIn("temperature: 0.2", compare_block)
        self.assertIn("is_compare_mode: true", compare_block)
        self.assertNotIn("top_k", compare_block)
        self.assertNotIn("vector_threshold", compare_block)
        self.assertNotIn("keyword_threshold", compare_block)
        self.assertNotIn("vector_weight", compare_block)

    def test_accurate_style_profile_uses_strict_values(self):
        html = self.chat_template
        match = re.search(r"accurate:\s*\{([^{}]*)\}", html, re.S)
        self.assertIsNotNone(match)
        accurate_block = match.group(1)
        self.assertIn("temperature: 0.0", accurate_block)
        self.assertIn('chat_style: "accurate"', accurate_block)
        self.assertIn('retrieval_mode: "agentic"', accurate_block)
        self.assertIn("top_k: 14", accurate_block)
        self.assertIn("vector_threshold: 0.18", accurate_block)
        self.assertIn("keyword_threshold: 0.22", accurate_block)
        self.assertIn("vector_weight: 0.45", accurate_block)

    def test_compare_payload_branch_is_dual_signal(self):
        html = self.chat_template
        self.assertIn("if (currentStyleConfig.is_compare_mode)", html)
        self.assertIn("payload.is_compare_mode = true;", html)
        self.assertIn('payload.retrieval_mode = "all";', html)
        self.assertIn("payload.top_k = currentStyleConfig.top_k;", html)
        self.assertIn(
            "payload.vector_threshold = currentStyleConfig.vector_threshold;", html
        )
        self.assertIn(
            "payload.keyword_threshold = currentStyleConfig.keyword_threshold;", html
        )
        self.assertIn("payload.vector_weight = currentStyleConfig.vector_weight;", html)

    def test_compare_loading_message_present(self):
        html = self.chat_template
        self.assertIn("const requestStyle = currentKbId ? currentChatStyle : \"balanced\";", html)
        self.assertIn(
            "Evaluating multiple retrieval strategies... This may take a moment.",
            html,
        )

    def test_chat_payload_contains_chat_style(self):
        html = self.chat_template
        self.assertIn("payload.chat_style = currentStyleConfig.chat_style || styleKey;", html)
        self.assertIn("payload.chat_style = styleKey;", html)

    def test_supplemental_trigger_prefers_new_metadata_shape(self):
        html = self.chat_template
        self.assertIn(
            "metadata?.retrieval_metrics?.supplemental_retrieval_triggered",
            html,
        )
        self.assertIn(
            "metadata?.supplemental_retrieval_triggered ??",
            html,
        )
        self.assertIn(
            'const supplementalTriggered = supplementalTriggeredBool ? "Yes" : "No";',
            html,
        )

    def test_dynamic_thresholds_and_accuracy_badge_present(self):
        html = self.chat_template
        self.assertIn("metadata?.quality_evaluation?.applied_thresholds", html)
        self.assertIn("metadata?.execution_profile?.accuracy_profile_applied", html)
        self.assertIn("Accuracy Profile Applied:", html)
        self.assertIn("Still retrieving evidence... Strict accuracy mode may take 6-12s.", html)

    def test_source_locator_panel_and_loading_skeleton_present(self):
        html = self.chat_template
        self.assertIn('id="sourcePreviewPanel"', html)
        self.assertIn("Citation Locator", html)
        self.assertIn('id="locatorPanelCloseBtn"', html)
        self.assertIn("function renderLocatorLoading()", html)
        self.assertIn("let locatorPanelOpen = false;", html)
        self.assertIn("function closeLocatorPanel()", html)
        self.assertIn("locator-skeleton", html)
        self.assertIn("data-locator-retry", html)

    def test_source_locator_click_flow_and_request_guard_present(self):
        html = self.chat_template
        self.assertIn("data-source-locate", html)
        self.assertIn("setLocatorPanelOpen(false);", html)
        self.assertIn('container.classList.toggle("locator-open", locatorPanelOpen);', html)
        self.assertIn("openLocatorPanel();", html)
        self.assertIn("const requestId = ++locatorRequestSeq;", html)
        self.assertIn("if (requestId !== locatorRequestSeq) return;", html)
        self.assertIn("renderLocatorLoading();", html)
        self.assertIn("/api/v1/documents/${encodeURIComponent(docId)}/chunks/${encodeURIComponent(chunkId)}/locator", html)

    def test_compare_cards_use_wrap_layout(self):
        html = self.chat_template
        self.assertIn(".multi-answer-grid {", html)
        self.assertIn("display: flex;", html)
        self.assertIn("flex-wrap: wrap;", html)
        self.assertIn("flex: 1 1 300px;", html)
        self.assertIn("max-width: 100%;", html)


if __name__ == "__main__":
    unittest.main()

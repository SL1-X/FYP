import unittest
from pathlib import Path

from app.utils.ui_i18n import get_ui_translations


class TestRuntimeUiI18N(unittest.TestCase):
    def test_zh_dictionary_contains_core_runtime_terms(self):
        zh = get_ui_translations("zh")
        self.assertEqual(zh.get("Home"), "首页")
        self.assertEqual(zh.get("Chat"), "聊天")
        self.assertEqual(zh.get("System Settings"), "系统设置")
        self.assertEqual(zh.get("Save Settings"), "保存设置")

    def test_base_template_includes_i18n_runtime_bootstrap(self):
        root = Path(__file__).resolve().parents[1]
        base_template = (root / "app" / "templates" / "base.html").read_text(encoding="utf-8")
        self.assertIn("ui-i18n-json", base_template)
        self.assertIn("window.uiTranslate", base_template)
        self.assertIn("window.applyUiTranslations", base_template)

    def test_settings_language_section_is_for_ui_display(self):
        root = Path(__file__).resolve().parents[1]
        settings_template = (root / "app" / "templates" / "settings.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("UI Language", settings_template)
        self.assertIn(
            "UI language only affects page display, not answer language policy.",
            settings_template,
        )


if __name__ == "__main__":
    unittest.main()

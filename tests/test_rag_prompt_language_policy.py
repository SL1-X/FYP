import unittest
from types import SimpleNamespace

from app.services.rag_service import RAGService
from app.services.settings_service import (
    DEFAULT_ANSWER_LAYOUT_PROMPT,
    DEFAULT_LANGUAGE_POLICY_PROMPT,
    DEFAULT_RAG_QUERY_PROMPT,
    DEFAULT_RAG_SYSTEM_PROMPT,
)


class TestRagPromptLanguagePolicy(unittest.TestCase):
    def test_default_prompts_use_english_source_tags(self):
        self.assertIn("[Source 1]", DEFAULT_RAG_SYSTEM_PROMPT)
        self.assertIn("[Source 1]", DEFAULT_RAG_QUERY_PROMPT)
        self.assertIn("[Source 1]", DEFAULT_ANSWER_LAYOUT_PROMPT)

    def test_default_prompts_require_english_only_for_english_questions(self):
        self.assertIn("English question -> English answer only", DEFAULT_LANGUAGE_POLICY_PROMPT)
        self.assertIn("Do not mix Chinese and English", DEFAULT_LANGUAGE_POLICY_PROMPT)
        self.assertIn(
            "Insufficient document evidence to determine the answer.",
            DEFAULT_RAG_SYSTEM_PROMPT,
        )

    def test_build_dynamic_format_hint_uses_english_labels(self):
        service = RAGService.__new__(RAGService)
        docs = [
            SimpleNamespace(metadata={"doc_name": "paper-a"}),
            SimpleNamespace(metadata={"doc_name": "paper-b"}),
        ]

        hint = service._build_dynamic_format_hint(
            "What architecture does the paper propose?",
            docs,
            confidence=72.5,
        )

        self.assertIn("Recommended format:", hint)
        self.assertIn("Evidence overview:", hint)
        self.assertIn("[Source N]", hint)
        self.assertNotIn("来源", hint)

    def test_build_llm_context_uses_english_source_labels(self):
        service = RAGService.__new__(RAGService)
        docs = [
            SimpleNamespace(
                metadata={
                    "doc_name": "Attention Is All You Need",
                    "doc_id": "doc-1",
                    "chunk_id": "chunk-1",
                    "chunk_level": "child",
                    "retrieval_type": "hybrid",
                },
                page_content="The Transformer is a new network architecture.",
            )
        ]

        context = service._build_llm_context(docs)

        self.assertIn("[Source 1]", context)
        self.assertIn("Document name:", context)
        self.assertIn("Evidence content:", context)
        self.assertNotIn("[来源1]", context)
        self.assertNotIn("文档名", context)

if __name__ == "__main__":
    unittest.main()

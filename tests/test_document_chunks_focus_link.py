import unittest
from pathlib import Path


class TestDocumentChunksFocusLink(unittest.TestCase):
    def test_document_chunks_template_supports_focus_query_highlight(self):
        root = Path(__file__).resolve().parents[1]
        template = (root / "app" / "templates" / "document_chunks.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("focus_chunk_id", template)
        self.assertIn("chunk-row-focused", template)
        self.assertIn("scrollIntoView", template)


if __name__ == "__main__":
    unittest.main()

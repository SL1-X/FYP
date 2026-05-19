import unittest
from unittest.mock import patch

from app.utils.document_loader import DocumentLoader


class _FakePdfPage:
    def __init__(self, text: str):
        self._text = text

    def get_text(self):
        return self._text

    def get_images(self, full=True):
        _ = full
        return []


class _FakePdf:
    def __init__(self, page_texts):
        self._pages = [_FakePdfPage(t) for t in page_texts]

    def __iter__(self):
        return iter(self._pages)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        _ = (exc_type, exc, tb)
        return False


class TestMetadataInheritance(unittest.TestCase):
    def test_pymupdf_inherits_heading_to_following_chunks(self):
        page_1 = (
            "6. Limited Explanation for Complex Queries\n"
            "Although the system ensures traceability, it may still return partial context.\n\n"
            "This paragraph should inherit the same section heading."
        )
        page_2 = (
            "6.1 Retrieval Constraints\n"
            "The second-level heading should override h2 while preserving h1.\n\n"
            "Another paragraph under the same subsection."
        )
        with patch(
            "app.utils.document_loader.fitz.open",
            return_value=_FakePdf([page_1, page_2]),
        ):
            docs = DocumentLoader._load_pdf_with_pymupdf("/tmp/fake.pdf")
        self.assertTrue(docs)

        first = docs[0].metadata
        self.assertEqual(first.get("h1"), "6. Limited Explanation for Complex Queries")
        self.assertEqual(first.get("section_title"), "6. Limited Explanation for Complex Queries")

        has_h2 = [d.metadata for d in docs if d.metadata.get("h2")]
        self.assertTrue(has_h2)
        self.assertEqual(has_h2[0].get("h1"), "6. Limited Explanation for Complex Queries")
        self.assertEqual(has_h2[0].get("h2"), "6.1 Retrieval Constraints")
        self.assertEqual(
            has_h2[0].get("section_title"),
            "6. Limited Explanation for Complex Queries / 6.1 Retrieval Constraints",
        )

    def test_no_untitled_section_placeholder_in_metadata(self):
        with patch(
            "app.utils.document_loader.fitz.open",
            return_value=_FakePdf(["Simple content without heading markers."]),
        ):
            docs = DocumentLoader._load_pdf_with_pymupdf("/tmp/fake.pdf")
        self.assertTrue(docs)
        for doc in docs:
            section_title = str(doc.metadata.get("section_title", ""))
            self.assertNotIn("Untitled Section", section_title)
            self.assertNotIn("未命名章节", section_title)


if __name__ == "__main__":
    unittest.main()

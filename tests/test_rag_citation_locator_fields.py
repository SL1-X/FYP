import unittest
from types import SimpleNamespace

from app.services.rag_service import RAGService


class TestRagCitationLocatorFields(unittest.TestCase):
    def test_extract_citations_contains_locator_fields(self):
        service = RAGService.__new__(RAGService)
        docs = [
            SimpleNamespace(
                metadata={
                    "retrieval_type": "hybrid",
                    "rerank_score": 0.7,
                    "vector_score": 0.5,
                    "keyword_score": 0.2,
                    "rrf_score": 0.4,
                    "chunk_level": "child",
                    "chunk_id": "doc-1_c3",
                    "doc_id": "doc-1",
                    "doc_name": "paper.pdf",
                    "page": 8,
                    "chunk_index": 2,
                    "h1": "A",
                    "h2": "B",
                    "h3": "C",
                    "section_title": "A / B / C",
                    "parent_chunk_id": "doc-1_p1",
                    "file_type": "pdf",
                },
                page_content="Matched sentence",
            )
        ]

        sources = service._extract_citations(docs)
        self.assertEqual(len(sources), 1)
        source = sources[0]
        self.assertEqual(source["doc_id"], "doc-1")
        self.assertEqual(source["chunk_id"], "doc-1_c3")
        self.assertEqual(source["page"], 8)
        self.assertEqual(source["chunk_index"], 2)
        self.assertEqual(source["h1"], "A")
        self.assertEqual(source["h2"], "B")
        self.assertEqual(source["h3"], "C")
        self.assertEqual(source["section_title"], "A / B / C")
        self.assertEqual(source["parent_chunk_id"], "doc-1_p1")
        self.assertEqual(source["file_type"], "pdf")

    def test_extract_citations_falls_back_when_locator_metadata_missing(self):
        service = RAGService.__new__(RAGService)
        docs = [
            SimpleNamespace(
                metadata={"chunk_id": "doc-2_c1", "doc_id": "doc-2", "doc_name": "notes.txt"},
                page_content="fallback test",
            )
        ]

        source = service._extract_citations(docs)[0]
        self.assertIsNone(source["page"])
        self.assertIsNone(source["chunk_index"])
        self.assertEqual(source["h1"], "")
        self.assertEqual(source["h2"], "")
        self.assertEqual(source["h3"], "")
        self.assertEqual(source["section_title"], "")
        self.assertIsNone(source["parent_chunk_id"])
        self.assertIsNone(source["file_type"])


if __name__ == "__main__":
    unittest.main()

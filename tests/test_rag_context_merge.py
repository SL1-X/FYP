import unittest

from langchain_core.documents import Document

from app.services.rag_service import RAGService


class TestRagContextMerge(unittest.TestCase):
    def _service(self) -> RAGService:
        service = RAGService.__new__(RAGService)
        service.settings = {}
        return service

    def _doc(
        self,
        *,
        doc_id: str,
        chunk_index: int,
        chunk_id: str,
        text: str,
        chunk_level: str = "child",
    ) -> Document:
        return Document(
            page_content=text,
            metadata={
                "doc_id": doc_id,
                "chunk_index": chunk_index,
                "chunk_id": chunk_id,
                "id": chunk_id,
                "chunk_level": chunk_level,
            },
        )

    def test_merge_adjacent_chunks_with_gap_one(self):
        service = self._service()
        docs = [
            self._doc(doc_id="doc-1", chunk_index=45, chunk_id="doc-1_c45", text="alpha one"),
            self._doc(doc_id="doc-1", chunk_index=46, chunk_id="doc-1_c46", text="beta two"),
            self._doc(doc_id="doc-1", chunk_index=48, chunk_id="doc-1_c48", text="gamma three"),
        ]
        merged_docs, stats = service._merge_adjacent_chunks_for_context(
            docs, max_tokens=500, max_gap=1
        )

        self.assertEqual(len(merged_docs), 1)
        merged = merged_docs[0]
        self.assertTrue(merged.metadata.get("context_merged"))
        self.assertEqual(
            merged.metadata.get("merged_from_chunk_ids"),
            ["doc-1_c45", "doc-1_c46", "doc-1_c48"],
        )
        self.assertEqual(merged.metadata.get("merged_chunk_span"), 4)
        self.assertEqual(stats["merged_context_blocks"], 1)
        self.assertEqual(stats["merged_chunk_count"], 3)
        self.assertEqual(stats["avg_merged_span"], 3.0)

    def test_cross_document_chunks_do_not_merge(self):
        service = self._service()
        docs = [
            self._doc(doc_id="doc-a", chunk_index=1, chunk_id="doc-a_c1", text="alpha"),
            self._doc(doc_id="doc-b", chunk_index=2, chunk_id="doc-b_c2", text="beta"),
        ]
        merged_docs, stats = service._merge_adjacent_chunks_for_context(
            docs, max_tokens=500, max_gap=1
        )

        self.assertEqual(len(merged_docs), 2)
        self.assertEqual(stats["merged_chunk_count"], 0)
        self.assertEqual(stats["avg_merged_span"], 0.0)

    def test_token_cap_splits_long_merge_chain(self):
        service = self._service()
        docs = [
            self._doc(
                doc_id="doc-1",
                chunk_index=1,
                chunk_id="doc-1_c1",
                text=" ".join(["alpha"] * 90),
            ),
            self._doc(
                doc_id="doc-1",
                chunk_index=2,
                chunk_id="doc-1_c2",
                text=" ".join(["beta"] * 90),
            ),
            self._doc(
                doc_id="doc-1",
                chunk_index=3,
                chunk_id="doc-1_c3",
                text=" ".join(["gamma"] * 90),
            ),
        ]
        merged_docs, stats = service._merge_adjacent_chunks_for_context(
            docs, max_tokens=180, max_gap=0
        )

        self.assertEqual(len(merged_docs), 2)
        first = merged_docs[0]
        second = merged_docs[1]
        self.assertTrue(first.metadata.get("context_merged"))
        self.assertEqual(first.metadata.get("merged_from_chunk_ids"), ["doc-1_c1", "doc-1_c2"])
        self.assertFalse(bool(second.metadata.get("context_merged")))
        self.assertEqual(stats["merged_chunk_count"], 2)
        self.assertEqual(stats["avg_merged_span"], 2.0)


if __name__ == "__main__":
    unittest.main()

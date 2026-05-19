import unittest
from types import SimpleNamespace

from app.services.retrieval_service import RetrievalService


class TestRetrievalChunkPolicy(unittest.TestCase):
    def _doc(self, level: str, chunk_id: str):
        return SimpleNamespace(metadata={"chunk_level": level, "id": chunk_id}, page_content=chunk_id)

    def test_child_only_filters_non_child(self):
        service = RetrievalService.__new__(RetrievalService)
        service._chunk_policy = lambda: "child_only"
        docs = [
            (self._doc("parent", "p1"), 0.9),
            (self._doc("standard", "s1"), 0.8),
            (self._doc("child", "c1"), 0.7),
        ]
        out = service._apply_chunk_policy(docs, top_k=10)
        self.assertEqual([d.metadata["id"] for d, _ in out], ["c1"])

    def test_child_first_prefers_child_then_standard_then_parent(self):
        service = RetrievalService.__new__(RetrievalService)
        service._chunk_policy = lambda: "child_first"
        docs = [
            (self._doc("parent", "p1"), 0.99),
            (self._doc("standard", "s1"), 0.95),
            (self._doc("child", "c1"), 0.90),
            (self._doc("unknown", "u1"), 0.88),
        ]
        out = service._apply_chunk_policy(docs, top_k=5)
        self.assertEqual([d.metadata["id"] for d, _ in out], ["c1", "s1", "p1", "u1"])


if __name__ == "__main__":
    unittest.main()

import importlib.util
import unittest
from pathlib import Path


def _load_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_retrieval_eval_v2.py"
    spec = importlib.util.spec_from_file_location("run_retrieval_eval_v2_mod", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class RetrievalEvalEvidenceMatchingTest(unittest.TestCase):
    def setUp(self):
        self.mod = _load_module()

    def test_evidence_match_by_substring(self):
        evidence = {
            "doc_id": "docA",
            "evidence_text": "RAG grounds answers with retrieved evidence",
        }
        chunk = {
            "chunk_id": "docA_c1",
            "doc_id": "docA",
            "content": "In practice, RAG grounds answers with retrieved evidence to reduce hallucination.",
        }
        matched = self.mod._evidence_matches_chunk(
            evidence=evidence,
            chunk=chunk,
            lexical_threshold=0.7,
            semantic_threshold=0.82,
            semantic_matcher=None,
        )
        self.assertTrue(matched)

    def test_evidence_match_by_lexical_recall(self):
        evidence = {
            "doc_id": "docA",
            "evidence_text": "retriever improves factual grounding quality",
        }
        chunk = {
            "chunk_id": "docA_c2",
            "doc_id": "docA",
            "content": "A strong retriever improves grounding quality in factual QA.",
        }
        matched = self.mod._evidence_matches_chunk(
            evidence=evidence,
            chunk=chunk,
            lexical_threshold=0.5,
            semantic_threshold=0.99,
            semantic_matcher=None,
        )
        self.assertTrue(matched)

    def test_metrics_evidence_text_reports_hit_and_recall(self):
        evidences = [
            {"doc_id": "docA", "evidence_text": "alpha beta gamma"},
            {"doc_id": "docB", "evidence_text": "delta epsilon"},
        ]
        retrieved = [
            {"chunk_id": "docA_c1", "doc_id": "docA", "content": "alpha beta gamma zeta"},
            {"chunk_id": "docC_c1", "doc_id": "docC", "content": "noise chunk"},
        ]
        metrics = self.mod.metrics_evidence_text(
            evidences,
            retrieved,
            lexical_threshold=0.7,
            semantic_threshold=0.82,
            semantic_matcher=None,
        )
        self.assertTrue(metrics["hit"])
        self.assertAlmostEqual(metrics["recall"], 0.5, places=4)
        self.assertEqual(metrics["hit_chunks"], ["docA_c1"])


if __name__ == "__main__":
    unittest.main()

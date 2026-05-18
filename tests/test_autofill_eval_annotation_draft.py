import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def load_script():
    script_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "autofill_eval_annotation_draft.py"
    )
    spec = spec_from_file_location("autofill_eval_annotation_draft", script_path)
    module = module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestAutofillEvalAnnotationDraft(unittest.TestCase):
    def test_build_question_uses_document_name_and_item_position(self):
        script = load_script()
        item = {
            "id": "KB6E-D001-Q02",
            "expected_claims": [
                {
                    "gold_evidence": [
                        {
                            "doc_name": "Attention Is All You Need.pdf",
                            "evidence_text": "We propose the Transformer architecture.",
                        }
                    ]
                }
            ],
        }

        question = script.build_question(item, "We propose the Transformer architecture.")

        self.assertIn("Attention Is All You Need", question)
        self.assertTrue(question.endswith("?"))

    def test_build_claim_extracts_a_short_answerable_snippet(self):
        script = load_script()
        claim = script.build_claim(
            "Abstract We propose the Transformer, a model based entirely on attention mechanisms.",
        )

        self.assertIn("Transformer", claim)
        self.assertLessEqual(len(claim.split()), 24)

    def test_classify_confidence_marks_noisy_ocr_as_low(self):
        script = load_script()
        confidence = script.classify_confidence(
            "RESEARCH CORONAVIRUS state and up corresponds to the receptorCryo-EM structure"
            " of the 2019-nCoV spike in the accessiblestate,whichisthoughttobeless stable",
        )

        self.assertEqual(confidence, "low")

    def test_autofill_item_populates_fields_and_marks_review_metadata(self):
        script = load_script()
        item = {
            "id": "KB6E-D002-Q01",
            "category": "factual",
            "question": "",
            "answerability": "answerable",
            "expected_claims": [
                {
                    "claim_id": "KB6E-D002-Q01-C1",
                    "claim": "",
                    "importance": "core",
                    "gold_evidence": [
                        {
                            "doc_id": "doc-1",
                            "doc_name": "Dense Passage Retrieval.pdf",
                            "chunk_id": "doc-1_c1",
                            "evidence_text": (
                                "Abstract We show that dense retrievers can outperform BM25 "
                                "for open-domain question answering."
                            ),
                        }
                    ],
                }
            ],
            "ideal_answer": "",
        }

        filled = script.autofill_item(item)

        self.assertTrue(filled["question"])
        self.assertTrue(filled["expected_claims"][0]["claim"])
        self.assertTrue(filled["ideal_answer"])
        self.assertTrue(filled["_draft_metadata"]["requires_review"])
        self.assertIn(
            filled["_draft_metadata"]["auto_fill_confidence"],
            {"medium", "high"},
        )


if __name__ == "__main__":
    unittest.main()

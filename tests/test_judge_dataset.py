import unittest

from app.training.judge_dataset import (
    build_evidence_text,
    build_judge_examples,
)


class TestJudgeDataset(unittest.TestCase):
    def setUp(self):
        self.dataset = [
            {
                "id": "ITEM-A1",
                "category": "factual",
                "question": "What does Adaptive-RAG use to choose a retrieval strategy?",
                "answerability": "answerable",
                "expected_claims": [
                    {
                        "claim_id": "ITEM-A1-C1",
                        "claim": "Adaptive-RAG uses query complexity to choose a strategy.",
                        "importance": "core",
                        "gold_evidence": [
                            {
                                "doc_id": "doc-1",
                                "doc_name": "paper.pdf",
                                "chunk_id": "doc-1_c1",
                                "evidence_text": "based on the query complexity",
                            }
                        ],
                    },
                    {
                        "claim_id": "ITEM-A1-C2",
                        "claim": "The process is operationalized with a classifier.",
                        "importance": "core",
                        "gold_evidence": [
                            {
                                "doc_id": "doc-1",
                                "doc_name": "paper.pdf",
                                "chunk_id": "doc-1_c2",
                                "evidence_text": "operationalized with a classifier",
                            }
                        ],
                    },
                ],
                "ideal_answer": (
                    "It selects the retrieval strategy based on query complexity "
                    "and operationalizes this with a classifier."
                ),
            },
            {
                "id": "ITEM-A2",
                "category": "factual",
                "question": "Which model was used?",
                "answerability": "answerable",
                "expected_claims": [
                    {
                        "claim_id": "ITEM-A2-C1",
                        "claim": "The model was Gemini Pro.",
                        "importance": "core",
                        "gold_evidence": [
                            {
                                "doc_id": "doc-2",
                                "doc_name": "paper-2.pdf",
                                "chunk_id": "doc-2_c1",
                                "evidence_text": "Gemini Pro",
                            }
                        ],
                    }
                ],
                "ideal_answer": "The model used was Gemini Pro.",
            },
            {
                "id": "ITEM-U1",
                "category": "unanswerable",
                "question": "What API key did the authors use?",
                "answerability": "unanswerable",
                "expected_behavior": "abstain",
                "expected_claims": [],
                "gold_evidence": [],
                "notes": "No API key is disclosed.",
            },
        ]

    def test_build_evidence_text_collects_unique_evidence(self):
        evidence = build_evidence_text(self.dataset[0])
        self.assertIn("based on the query complexity", evidence)
        self.assertIn("operationalized with a classifier", evidence)

    def test_build_judge_examples_creates_positive_and_negative_pairs(self):
        examples = build_judge_examples(self.dataset)
        self.assertGreaterEqual(len(examples), 6)

        labels_by_item = {}
        for ex in examples:
            labels_by_item.setdefault(ex["source_item_id"], set()).add(ex["label"])
            self.assertIn(ex["split"], {"train", "val", "test"})

        self.assertEqual(labels_by_item["ITEM-A1"], {0, 1})
        self.assertEqual(labels_by_item["ITEM-A2"], {0, 1})
        self.assertEqual(labels_by_item["ITEM-U1"], {0, 1})

    def test_examples_for_same_source_item_share_the_same_split(self):
        examples = build_judge_examples(self.dataset)
        split_by_item = {}
        for ex in examples:
            item_id = ex["source_item_id"]
            split_by_item.setdefault(item_id, ex["split"])
            self.assertEqual(split_by_item[item_id], ex["split"])


if __name__ == "__main__":
    unittest.main()

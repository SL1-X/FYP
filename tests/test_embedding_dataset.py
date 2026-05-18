import builtins
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

EMBEDDING_DATASET_MODULE = None
build_embedding_triplets = None
collect_gold_chunk_ids = None


def load_embedding_dataset_module():
    module_path = (
        Path(__file__).resolve().parent.parent
        / "app"
        / "training"
        / "embedding_dataset.py"
    )
    spec = spec_from_file_location("test_embedding_dataset_module", module_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


EMBEDDING_DATASET_MODULE = load_embedding_dataset_module()
build_embedding_triplets = EMBEDDING_DATASET_MODULE.build_embedding_triplets
collect_gold_chunk_ids = EMBEDDING_DATASET_MODULE.collect_gold_chunk_ids


class FakeEmbedder:
    def rank(self, query, documents, top_k):
        ordered = []
        for idx, doc in enumerate(documents):
            score = 1.0 if "wrong" in doc["content"].lower() else 0.5 - idx * 0.01
            ordered.append((doc["chunk_id"], score))
        ordered.sort(key=lambda row: row[1], reverse=True)
        return ordered[:top_k]


class GoldOnlyEmbedder:
    def rank(self, query, documents, top_k):
        return [
            (doc["chunk_id"], 1.0 - idx * 0.01)
            for idx, doc in enumerate(documents[:top_k])
        ]


class TestEmbeddingDataset(unittest.TestCase):
    def setUp(self):
        self.dataset = [
            {
                "id": "Q1",
                "category": "factual",
                "question": "What risk can RAG mitigate?",
                "answerability": "answerable",
                "expected_claims": [
                    {
                        "claim_id": "Q1-C1",
                        "claim": "RAG mitigates hallucinations.",
                        "importance": "core",
                        "gold_evidence": [{"chunk_id": "c1"}],
                    },
                    {
                        "claim_id": "Q1-C2",
                        "claim": "RAG also grounds answers in retrieved evidence.",
                        "importance": "supporting",
                        "gold_evidence": [{"chunk_id": "c1"}, {"chunk_id": "c4"}],
                    },
                ],
            },
            {
                "id": "Q2",
                "category": "factual",
                "question": "Which module retrieves documents?",
                "answerability": "answerable",
                "expected_claims": [
                    {
                        "claim_id": "Q2-C1",
                        "claim": "The retriever does.",
                        "importance": "core",
                        "gold_evidence": [{"chunk_id": "c2"}],
                    }
                ],
            },
            {
                "id": "Q3",
                "category": "unanswerable",
                "question": "What API key was used?",
                "answerability": "unanswerable",
                "expected_claims": [],
            },
        ]
        self.chunks = [
            {
                "chunk_id": "c1",
                "content": "RAG can mitigate hallucinations with grounding.",
            },
            {"chunk_id": "c2", "content": "The retriever module fetches documents."},
            {"chunk_id": "c4", "content": "Grounding answers in retrieved evidence improves faithfulness."},
            {"chunk_id": "c3", "content": "This wrong passage is top-ranked but not gold."},
        ]

    def test_collect_gold_chunk_ids_deduplicates_claim_evidence(self):
        self.assertEqual(collect_gold_chunk_ids(self.dataset[0]), ["c1", "c4"])

    def test_build_embedding_triplets_skips_unanswerable_items(self):
        rows = build_embedding_triplets(
            self.dataset,
            self.chunks,
            embedder=FakeEmbedder(),
            top_k=3,
            seed=7,
        )
        self.assertEqual({row["source_item_id"] for row in rows}, {"Q1", "Q2"})

    def test_build_embedding_triplets_uses_hard_negative_when_available(self):
        rows = build_embedding_triplets(
            self.dataset,
            self.chunks,
            embedder=FakeEmbedder(),
            top_k=3,
            seed=7,
        )
        q1_rows = [item for item in rows if item["source_item_id"] == "Q1"]
        self.assertEqual({row["positive_chunk_id"] for row in q1_rows}, {"c1", "c4"})
        self.assertTrue(q1_rows)
        for row in q1_rows:
            self.assertEqual(row["negative_chunk_id"], "c3")
            self.assertEqual(row["negative_type"], "hard")

    def test_build_embedding_triplets_uses_query_positive_negative_fields(self):
        rows = build_embedding_triplets(
            self.dataset,
            self.chunks,
            embedder=FakeEmbedder(),
            top_k=3,
            seed=7,
        )
        row = rows[0]
        self.assertIn("query", row)
        self.assertIn("positive", row)
        self.assertIn("negative", row)
        self.assertNotIn("question", row)
        self.assertNotIn("positive_text", row)
        self.assertNotIn("negative_text", row)

    def test_build_embedding_triplets_falls_back_to_easy_negative(self):
        rows = build_embedding_triplets(
            self.dataset[:1],
            self.chunks[:2],
            embedder=GoldOnlyEmbedder(),
            top_k=1,
            seed=7,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["negative_chunk_id"], "c2")
        self.assertEqual(rows[0]["negative_type"], "easy")

    def test_build_embedding_triplets_uses_stable_fallback_identity_for_missing_ids(self):
        dataset = [
            {
                "question": "What risk can RAG mitigate?",
                "answerability": "answerable",
                "expected_claims": [{"gold_evidence": [{"chunk_id": "c1"}]}],
            },
            {
                "question": "Which module retrieves documents?",
                "answerability": "answerable",
                "expected_claims": [{"gold_evidence": [{"chunk_id": "c2"}]}],
            },
        ]
        rows = build_embedding_triplets(
            dataset,
            self.chunks,
            embedder=FakeEmbedder(),
            top_k=3,
            seed=7,
        )
        self.assertEqual(len({row["source_item_id"] for row in rows}), 2)
        self.assertEqual(len({row["id"] for row in rows}), len(rows))

    def test_build_embedding_triplets_skips_items_without_available_negative(self):
        dataset = [
            {
                "id": "Q-single",
                "question": "Question with only gold chunks?",
                "answerability": "answerable",
                "expected_claims": [{"gold_evidence": [{"chunk_id": "c1"}, {"chunk_id": "c2"}]}],
            },
            self.dataset[1],
        ]
        rows = build_embedding_triplets(
            dataset,
            [self.chunks[0], self.chunks[1]],
            embedder=GoldOnlyEmbedder(),
            top_k=1,
            seed=7,
        )
        self.assertEqual({row["source_item_id"] for row in rows}, {"Q2"})

    def test_examples_from_same_source_item_share_split(self):
        rows = build_embedding_triplets(
            self.dataset,
            self.chunks,
            embedder=FakeEmbedder(),
            top_k=3,
            seed=7,
        )
        q1_rows = [row for row in rows if row["source_item_id"] == "Q1"]
        self.assertGreater(len(q1_rows), 1)
        split_by_item = {}
        for row in rows:
            split_by_item.setdefault(row["source_item_id"], row["split"])
            self.assertEqual(split_by_item[row["source_item_id"]], row["split"])

    def test_cli_limit_slices_dataset_before_building(self):
        script = load_build_embedding_script()
        dataset = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
        self.assertEqual(script.limit_dataset(dataset, limit=0), dataset)
        self.assertEqual(script.limit_dataset(dataset, limit=2), dataset[:2])

    def test_cli_summary_counts_splits_and_negative_types(self):
        script = load_build_embedding_script()
        summary = script.build_summary(
            output_path="output.jsonl",
            dataset_items=[{"id": "Q1"}, {"id": "Q2"}],
            chunks=[{"chunk_id": "c1"}, {"chunk_id": "c2"}, {"chunk_id": "c3"}],
            examples=[
                {"split": "train", "negative_type": "hard"},
                {"split": "train", "negative_type": "easy"},
                {"split": "val", "negative_type": "hard"},
            ],
        )
        self.assertEqual(summary["dataset"], 2)
        self.assertEqual(summary["chunks"], 3)
        self.assertEqual(summary["output"], "output.jsonl")
        self.assertEqual(summary["examples"], 3)
        self.assertEqual(summary["splits"], {"train": 2, "val": 1})
        self.assertEqual(summary["negative_types"], {"hard": 2, "easy": 1})

    def test_cli_module_import_stays_lightweight(self):
        blocked_modules = {
            "app",
            "app.training",
            "app.training.embedding_dataset",
            "sentence_transformers",
        }
        script = load_build_embedding_script(blocked_imports=blocked_modules)
        parser = script.build_parser()
        self.assertEqual(
            parser.description,
            "Build embedding triplet training examples from an eval dataset",
        )

    def test_cli_helper_loader_does_not_import_app_package(self):
        script = load_build_embedding_script()
        blocked_modules = {
            "app",
            "app.training",
            "app.training.embedding_dataset",
        }
        helpers = call_with_blocked_imports(
            script.load_embedding_dataset_helpers,
            blocked_imports=blocked_modules,
        )
        self.assertEqual(
            [helper.__name__ for helper in helpers],
            [
                "load_dataset",
                "load_chunks",
                "build_embedding_triplets",
                "write_jsonl",
            ],
        )
        helper_paths = [Path(helper.__code__.co_filename).resolve() for helper in helpers]
        expected_path = (
            Path(__file__).resolve().parent.parent
            / "app"
            / "training"
            / "embedding_dataset.py"
        ).resolve()
        self.assertEqual(helper_paths, [expected_path] * 4)


def load_build_embedding_script(blocked_imports=None):
    script_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "build_embedding_train_dataset.py"
    )
    spec = spec_from_file_location("build_embedding_train_dataset", script_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    blocked_imports = set(blocked_imports or [])
    original_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in blocked_imports:
            raise AssertionError(f"Unexpected import during lightweight path: {name}")
        return original_import(name, globals, locals, fromlist, level)

    builtins.__import__ = guarded_import
    try:
        spec.loader.exec_module(module)
    finally:
        builtins.__import__ = original_import
    return module


def call_with_blocked_imports(fn, *, blocked_imports):
    original_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in blocked_imports:
            raise AssertionError(f"Unexpected import during lightweight path: {name}")
        return original_import(name, globals, locals, fromlist, level)

    builtins.__import__ = guarded_import
    try:
        return fn()
    finally:
        builtins.__import__ = original_import


if __name__ == "__main__":
    unittest.main()

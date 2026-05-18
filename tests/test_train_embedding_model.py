import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock


def load_train_embedding_model_script():
    script_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "train_embedding_model.py"
    )
    spec = spec_from_file_location("train_embedding_model", script_path)
    module = module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestTrainEmbeddingModelHelpers(unittest.TestCase):
    def test_load_jsonl_reads_objects_and_skips_blank_lines(self):
        script = load_train_embedding_model_script()
        with TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "triplets.jsonl"
            dataset_path.write_text(
                '{"query":"q1","positive":"p1","negative":"n1","split":"train"}\n'
                '\n'
                '{"query":"q2","positive":"p2","negative":"n2","split":"val"}\n',
                encoding="utf-8",
            )

            records = script.load_jsonl(dataset_path)

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["query"], "q1")
        self.assertEqual(records[1]["split"], "val")

    def test_load_jsonl_rejects_malformed_rows(self):
        script = load_train_embedding_model_script()
        with TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "triplets.jsonl"
            dataset_path.write_text('{"query":"ok"}\nnot-json\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Malformed JSONL row at line 2"):
                script.load_jsonl(dataset_path)

    def test_split_records_groups_rows_by_split(self):
        script = load_train_embedding_model_script()
        records = [
            {"id": "train-1", "split": "train"},
            {"id": "val-1", "split": "val"},
            {"id": "train-2", "split": "train"},
            {"id": "test-1", "split": "test"},
        ]

        grouped = script.split_records(records)

        self.assertEqual(
            grouped,
            {
                "train": [
                    {"id": "train-1", "split": "train"},
                    {"id": "train-2", "split": "train"},
                ],
                "val": [{"id": "val-1", "split": "val"}],
                "test": [{"id": "test-1", "split": "test"}],
            },
        )

    def test_validate_records_rejects_missing_required_triplet_fields(self):
        script = load_train_embedding_model_script()
        base_record = {
            "id": "row-1",
            "split": "train",
            "query": "What does the retriever do?",
            "positive": "It fetches relevant chunks.",
            "negative": "It ignores the corpus.",
        }

        for missing_field in ("query", "positive", "negative"):
            with self.subTest(missing_field=missing_field):
                record = dict(base_record)
                record.pop(missing_field)

                with self.assertRaisesRegex(ValueError, missing_field):
                    script.validate_records([record])

    def test_validate_records_rejects_unknown_split_values(self):
        script = load_train_embedding_model_script()
        records = [
            {
                "id": "row-1",
                "split": "dev",
                "query": "What does the retriever do?",
                "positive": "It fetches relevant chunks.",
                "negative": "It ignores the corpus.",
            }
        ]

        with self.assertRaisesRegex(
            ValueError,
            r"Record 1 has invalid split 'dev'; expected one of: train, val, test",
        ):
            script.validate_records(records)

    def test_compute_pairwise_metrics_prefers_higher_positive_similarity(self):
        script = load_train_embedding_model_script()
        similarities = [
            {"positive_similarity": 0.91, "negative_similarity": 0.12},
            {"positive_similarity": 0.74, "negative_similarity": 0.31},
            {"positive_similarity": 0.45, "negative_similarity": 0.62},
        ]

        metrics = script.compute_pairwise_metrics(similarities)

        self.assertAlmostEqual(metrics["pairwise_accuracy"], 2 / 3, places=6)
        self.assertAlmostEqual(
            metrics["average_positive_similarity"],
            0.7,
            places=6,
        )
        self.assertAlmostEqual(
            metrics["average_negative_similarity"],
            0.35,
            places=6,
        )

    def test_compute_pairwise_metrics_encodes_query_positive_and_negative_texts(self):
        script = load_train_embedding_model_script()

        class FakeModel:
            def __init__(self):
                self.calls = []

            def encode(self, texts, normalize_embeddings=True):
                self.calls.append((list(texts), normalize_embeddings))
                mapping = {
                    "q-good": [1.0, 0.0],
                    "p-good": [1.0, 0.0],
                    "n-good": [0.0, 1.0],
                    "q-bad": [1.0, 0.0],
                    "p-bad": [0.0, 1.0],
                    "n-bad": [1.0, 0.0],
                }
                return [mapping[text] for text in texts]

        records = [
            {"query": "q-good", "positive": "p-good", "negative": "n-good"},
            {"query": "q-bad", "positive": "p-bad", "negative": "n-bad"},
        ]
        model = FakeModel()

        metrics = script.compute_pairwise_metrics(model, records, batch_size=1)

        self.assertEqual(metrics["pairwise_accuracy"], 0.5)
        self.assertAlmostEqual(metrics["average_positive_similarity"], 0.5, places=6)
        self.assertAlmostEqual(metrics["average_negative_similarity"], 0.5, places=6)
        self.assertEqual(
            model.calls,
            [
                (["q-good"], True),
                (["p-good"], True),
                (["n-good"], True),
                (["q-bad"], True),
                (["p-bad"], True),
                (["n-bad"], True),
            ],
        )

    def test_build_summary_includes_split_counts_loss_history_and_metrics(self):
        script = load_train_embedding_model_script()
        summary = script.build_summary(
            dataset="exports/embedding_triplets.jsonl",
            output_dir="artifacts/embedding-run",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            epochs=3,
            batch_size=8,
            learning_rate=2e-5,
            train_records=[{"id": "train-1"}, {"id": "train-2"}],
            val_records=[{"id": "val-1"}],
            test_records=[],
            epoch_losses=[1.234, 0.876, 0.654],
            val_metrics={"pairwise_accuracy": 1.0},
            test_metrics=None,
        )

        self.assertEqual(summary["dataset"], "exports/embedding_triplets.jsonl")
        self.assertEqual(summary["output_dir"], "artifacts/embedding-run")
        self.assertEqual(summary["model_name"], "sentence-transformers/all-MiniLM-L6-v2")
        self.assertEqual(summary["loss_name"], "MultipleNegativesRankingLoss")
        self.assertEqual(summary["epochs"], 3)
        self.assertEqual(summary["batch_size"], 8)
        self.assertEqual(summary["learning_rate"], 2e-5)
        self.assertEqual(summary["train_examples"], 2)
        self.assertEqual(summary["val_examples"], 1)
        self.assertEqual(summary["test_examples"], 0)
        self.assertEqual(summary["train_loss_by_epoch"], [1.234, 0.876, 0.654])
        self.assertEqual(summary["val_metrics"], {"pairwise_accuracy": 1.0})
        self.assertNotIn("test_metrics", summary)

    def test_run_training_workflow_trains_saves_and_summarizes(self):
        script = load_train_embedding_model_script()
        grouped_records = {
            "train": [
                {
                    "query": "How does retrieval help?",
                    "positive": "Retrieval grounds generation with relevant text.",
                    "negative": "This section only lists UI colors.",
                    "split": "train",
                }
            ],
            "val": [
                {
                    "query": "What does the retriever do?",
                    "positive": "The retriever fetches relevant chunks.",
                    "negative": "The answer formatter changes punctuation.",
                    "split": "val",
                }
            ],
            "test": [
                {
                    "query": "What does reranking improve?",
                    "positive": "Reranking improves result ordering.",
                    "negative": "This paragraph is about CSS layout.",
                    "split": "test",
                }
            ],
        }

        class FakeModel:
            def __init__(self):
                self.saved_paths = []

            def save(self, output_dir):
                self.saved_paths.append(output_dir)

        fake_model = FakeModel()
        with TemporaryDirectory() as temp_dir:
            with (
                mock.patch.object(
                    script,
                    "load_sentence_transformer",
                    return_value=fake_model,
                ),
                mock.patch.object(
                    script,
                    "fit_sentence_transformer",
                    return_value=[0.91, 0.42],
                ) as fit_mock,
                mock.patch.object(
                    script,
                    "compute_pairwise_metrics",
                    side_effect=[
                        {"pairwise_accuracy": 1.0},
                        {"pairwise_accuracy": 0.5},
                    ],
                ) as metrics_mock,
            ):
                summary = script.run_training_workflow(
                    dataset="exports/embedding_triplets.jsonl",
                    output_dir=temp_dir,
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    epochs=2,
                    batch_size=4,
                    learning_rate=1e-5,
                    grouped_records=grouped_records,
                )

        fit_mock.assert_called_once_with(
            fake_model,
            grouped_records["train"],
            epochs=2,
            batch_size=4,
            learning_rate=1e-5,
        )
        self.assertEqual(metrics_mock.call_count, 2)
        self.assertEqual(fake_model.saved_paths, [temp_dir])
        self.assertEqual(summary["train_examples"], 1)
        self.assertEqual(summary["val_examples"], 1)
        self.assertEqual(summary["test_examples"], 1)
        self.assertEqual(summary["train_loss_by_epoch"], [0.91, 0.42])
        self.assertEqual(summary["val_metrics"], {"pairwise_accuracy": 1.0})
        self.assertEqual(summary["test_metrics"], {"pairwise_accuracy": 0.5})

    def test_run_training_workflow_requires_train_split(self):
        script = load_train_embedding_model_script()

        with self.assertRaisesRegex(
            ValueError,
            "Dataset must contain at least one train record",
        ):
            script.run_training_workflow(
                dataset="exports/embedding_triplets.jsonl",
                output_dir="unused-output",
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                epochs=1,
                batch_size=4,
                learning_rate=1e-5,
                grouped_records={"train": [], "val": [], "test": []},
            )

    def test_build_parser_help_mentions_required_dataset_and_output_args(self):
        script = load_train_embedding_model_script()

        help_text = script.build_parser().format_help()

        self.assertIn("--dataset", help_text)
        self.assertIn("--output-dir", help_text)
        self.assertIn("MultipleNegativesRankingLoss", help_text)
        self.assertIn("triplet JSONL data", help_text)


if __name__ == "__main__":
    unittest.main()

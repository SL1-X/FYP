import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch


def load_clean_triplets_script():
    script_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "clean_embedding_triplets.py"
    )
    spec = spec_from_file_location("clean_embedding_triplets", script_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestCleanEmbeddingTriplets(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "id": "keep-1",
                "query": "What risk can RAG mitigate?",
                "positive": "RAG can mitigate hallucinations with grounding.",
                "negative": "This section describes retrieval failures under a different setting elsewhere.",
                "positive_chunk_id": "p1",
                "negative_chunk_id": "n-keep",
            },
            {
                "id": "drop-short",
                "query": "Who is John Cabot's child?",
                "positive": "John Cabot's son is Sebastian Cabot.",
                "negative": "Cabot.",
                "positive_chunk_id": "p2",
                "negative_chunk_id": "n-short",
            },
            {
                "id": "drop-header",
                "query": "How do BM25 systems compare?",
                "positive": "Pyserini BM25 outperforms rank-bm25 at Recall@3.",
                "negative": "Recall@k rank-bm25 PyseriniBM25 PyseriniGain(%)",
                "positive_chunk_id": "p3",
                "negative_chunk_id": "n-header",
            },
            {
                "id": "reuse-1",
                "query": "Q1",
                "positive": "P1",
                "negative": "A long enough negative passage about another result in the paper.",
                "positive_chunk_id": "p4",
                "negative_chunk_id": "n-reuse",
            },
            {
                "id": "reuse-2",
                "query": "Q2",
                "positive": "P2",
                "negative": "A long enough negative passage about another result in the paper.",
                "positive_chunk_id": "p5",
                "negative_chunk_id": "n-reuse",
            },
            {
                "id": "reuse-3",
                "query": "Q3",
                "positive": "P3",
                "negative": "A long enough negative passage about another result in the paper.",
                "positive_chunk_id": "p6",
                "negative_chunk_id": "n-reuse",
            },
        ]

    def test_clean_rows_drops_short_negative(self):
        script = load_clean_triplets_script()
        kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=10,
            max_negative_reuse=3,
        )
        kept_ids = [row["id"] for row in kept]
        self.assertEqual(kept_ids, ["keep-1", "reuse-1", "reuse-2", "reuse-3"])
        self.assertEqual(report["drop_reasons"]["short_negative"], 1)

    def test_clean_rows_drops_header_like_negative(self):
        script = load_clean_triplets_script()
        kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=3,
            max_negative_reuse=3,
        )
        kept_ids = [row["id"] for row in kept]
        self.assertEqual(kept_ids, ["keep-1", "reuse-1", "reuse-2", "reuse-3"])
        self.assertEqual(report["drop_reasons"]["fragment_negative"], 1)

    def test_clean_rows_enforces_negative_reuse_cap_in_input_order(self):
        script = load_clean_triplets_script()
        kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=3,
            max_negative_reuse=2,
        )
        kept_ids = [row["id"] for row in kept]
        self.assertEqual(kept_ids, ["keep-1", "reuse-1", "reuse-2"])
        self.assertEqual(report["drop_reasons"]["negative_reuse_cap"], 1)

    def test_clean_rows_preserves_valid_rows(self):
        script = load_clean_triplets_script()
        valid_rows = [
            self.rows[0],
            self.rows[3],
            self.rows[4],
            self.rows[5],
        ]
        kept, report = script.clean_rows(
            valid_rows,
            min_negative_tokens=10,
            max_negative_reuse=3,
        )
        kept_ids = [row["id"] for row in kept]
        self.assertEqual(kept_ids, ["keep-1", "reuse-1", "reuse-2", "reuse-3"])
        self.assertEqual(report["kept_rows"], 4)
        self.assertEqual(report["dropped_examples"], [])

    def test_clean_rows_reports_dropped_examples(self):
        script = load_clean_triplets_script()
        _kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=3,
            max_negative_reuse=2,
        )
        self.assertEqual(
            report["dropped_examples"],
            [
                {
                    "id": "drop-short",
                    "reason": "short_negative",
                    "negative_chunk_id": "n-short",
                },
                {
                    "id": "drop-header",
                    "reason": "fragment_negative",
                    "negative_chunk_id": "n-header",
                },
                {
                    "id": "reuse-3",
                    "reason": "negative_reuse_cap",
                    "negative_chunk_id": "n-reuse",
                },
            ],
        )

    def test_clean_rows_enforces_reuse_cap_for_zero_chunk_id(self):
        script = load_clean_triplets_script()
        rows = [
            {
                "id": "zero-1",
                "negative": "A sufficiently long negative passage from elsewhere in the corpus.",
                "negative_chunk_id": 0,
            },
            {
                "id": "zero-2",
                "negative": "A sufficiently long negative passage from elsewhere in the corpus.",
                "negative_chunk_id": 0,
            },
            {
                "id": "zero-3",
                "negative": "A sufficiently long negative passage from elsewhere in the corpus.",
                "negative_chunk_id": 0,
            },
        ]

        kept, report = script.clean_rows(
            rows,
            min_negative_tokens=3,
            max_negative_reuse=2,
        )

        self.assertEqual([row["id"] for row in kept], ["zero-1", "zero-2"])
        self.assertEqual(report["drop_reasons"]["negative_reuse_cap"], 1)

    def test_clean_rows_rejects_container_negative_chunk_id(self):
        script = load_clean_triplets_script()
        rows = [
            {
                "id": "bad-id",
                "negative": "A sufficiently long negative passage from elsewhere in the corpus.",
                "negative_chunk_id": [],
            }
        ]

        with self.assertRaisesRegex(ValueError, "negative_chunk_id"):
            script.clean_rows(
                rows,
                min_negative_tokens=3,
                max_negative_reuse=2,
            )

    def test_build_report_includes_paths_and_full_summary(self):
        script = load_clean_triplets_script()
        _kept, report = script.clean_rows(
            self.rows,
            min_negative_tokens=3,
            max_negative_reuse=2,
        )

        full_report = script.build_report(
            input_path="input.jsonl",
            output_path="output.jsonl",
            report_path="report.json",
            kept_rows=[
                self.rows[0],
                self.rows[3],
                self.rows[4],
            ],
            report=report,
        )

        self.assertEqual(
            full_report,
            {
                "input_path": "input.jsonl",
                "output_path": "output.jsonl",
                "report_path": "report.json",
                "total_rows": 6,
                "kept_rows": 3,
                "dropped_rows": 3,
                "drop_reasons": {
                    "short_negative": 1,
                    "fragment_negative": 1,
                    "negative_reuse_cap": 1,
                },
                "dropped_examples": [
                    {
                        "id": "drop-short",
                        "reason": "short_negative",
                        "negative_chunk_id": "n-short",
                    },
                    {
                        "id": "drop-header",
                        "reason": "fragment_negative",
                        "negative_chunk_id": "n-header",
                    },
                    {
                        "id": "reuse-3",
                        "reason": "negative_reuse_cap",
                        "negative_chunk_id": "n-reuse",
                    },
                ],
            },
        )

    def test_main_writes_outputs_and_stdout_summary(self):
        script = load_clean_triplets_script()
        rows = [
            {
                "id": "keep-1",
                "query": "q1",
                "positive": "p1",
                "negative": "A sufficiently long negative passage from another document.",
                "positive_chunk_id": "p1",
                "negative_chunk_id": "n-1",
            },
            {
                "id": "drop-short",
                "query": "q2",
                "positive": "p2",
                "negative": "too short",
                "positive_chunk_id": "p2",
                "negative_chunk_id": "n-2",
            },
            {
                "id": "keep-2",
                "query": "q3",
                "positive": "p3",
                "negative": "Another sufficiently long negative passage from elsewhere.",
                "positive_chunk_id": "p3",
                "negative_chunk_id": "n-reuse",
            },
            {
                "id": "drop-reuse",
                "query": "q4",
                "positive": "p4",
                "negative": "Yet another sufficiently long negative passage from elsewhere.",
                "positive_chunk_id": "p4",
                "negative_chunk_id": "n-reuse",
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            input_path = tmp_path / "input.jsonl"
            output_path = tmp_path / "output" / "cleaned.jsonl"
            report_path = tmp_path / "reports" / "report.json"

            with input_path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=True))
                    handle.write("\n")

            stdout = io.StringIO()
            argv = [
                "clean_embedding_triplets.py",
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--report",
                str(report_path),
                "--min-negative-tokens",
                "3",
                "--max-negative-reuse",
                "1",
            ]

            with patch("sys.argv", argv), redirect_stdout(stdout):
                result = script.main()

            self.assertEqual(result, 0)
            self.assertTrue(output_path.exists())
            self.assertTrue(report_path.exists())

            cleaned_rows = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([row["id"] for row in cleaned_rows], ["keep-1", "keep-2"])

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(
                report,
                {
                    "input_path": str(input_path),
                    "output_path": str(output_path),
                    "report_path": str(report_path),
                    "total_rows": 4,
                    "kept_rows": 2,
                    "dropped_rows": 2,
                    "drop_reasons": {
                        "negative_reuse_cap": 1,
                        "short_negative": 1,
                    },
                    "dropped_examples": [
                        {
                            "id": "drop-short",
                            "reason": "short_negative",
                            "negative_chunk_id": "n-2",
                        },
                        {
                            "id": "drop-reuse",
                            "reason": "negative_reuse_cap",
                            "negative_chunk_id": "n-reuse",
                        },
                    ],
                },
            )

            stdout_summary = json.loads(stdout.getvalue().strip())
            self.assertEqual(
                stdout_summary,
                {
                    "input": str(input_path),
                    "output": str(output_path),
                    "report": str(report_path),
                    "kept_rows": 2,
                    "dropped_rows": 2,
                },
            )


if __name__ == "__main__":
    unittest.main()

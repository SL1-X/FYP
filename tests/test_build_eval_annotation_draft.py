import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def load_script():
    script_path = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "build_eval_annotation_draft.py"
    )
    spec = spec_from_file_location("build_eval_annotation_draft", script_path)
    module = module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestBuildEvalAnnotationDraft(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {
                "doc_id": "doc-a",
                "doc_name": "paper-a.pdf",
                "chunk_id": "doc-a_c1",
                "chunk_level": "child",
                "chunk_index": 1,
                "content": "This chunk explains retrieval-augmented generation in detail.",
            },
            {
                "doc_id": "doc-a",
                "doc_name": "paper-a.pdf",
                "chunk_id": "doc-a_p0",
                "chunk_level": "parent",
                "chunk_index": 0,
                "content": "Parent chunk that should lose to child chunks.",
            },
            {
                "doc_id": "doc-b",
                "doc_name": "paper-b.pdf",
                "chunk_id": "doc-b_c1",
                "chunk_level": "child",
                "chunk_index": 0,
                "content": "This chunk explains why retrievers improve grounding quality.",
            },
            {
                "doc_id": "doc-c",
                "doc_name": "paper-c.pdf",
                "chunk_id": "doc-c_c1",
                "chunk_level": "child",
                "chunk_index": 0,
                "content": "tiny",
            },
        ]

    def test_group_chunks_by_document_keeps_documents_separate(self):
        script = load_script()
        grouped = script.group_chunks_by_document(self.chunks)
        self.assertEqual(list(grouped.keys()), ["doc-a", "doc-b", "doc-c"])
        self.assertEqual(len(grouped["doc-a"]), 2)

    def test_select_representative_chunks_prefers_child_and_filters_short_content(self):
        script = load_script()
        grouped = script.group_chunks_by_document(self.chunks)
        selected = script.select_representative_chunks(
            grouped["doc-a"],
            questions_per_doc=1,
            min_chars=20,
        )
        self.assertEqual([chunk["chunk_id"] for chunk in selected], ["doc-a_c1"])

    def test_build_draft_items_emits_eval_like_schema(self):
        script = load_script()
        items = script.build_draft_items(
            chunks_by_doc={
                "doc-a": [self.chunks[0]],
            },
            kb_id="6e149b78cd22477ead4b1661032c364f",
            questions_per_doc=1,
            min_chars=20,
        )
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item["category"], "factual")
        self.assertEqual(item["question"], "")
        self.assertEqual(item["answerability"], "answerable")
        self.assertEqual(item["ideal_answer"], "")
        self.assertEqual(item["expected_claims"][0]["claim"], "")
        self.assertEqual(
            item["expected_claims"][0]["gold_evidence"][0]["chunk_id"],
            "doc-a_c1",
        )

    def test_build_draft_items_generates_stable_ids(self):
        script = load_script()
        items = script.build_draft_items(
            chunks_by_doc={
                "doc-a": [self.chunks[0]],
                "doc-b": [self.chunks[2]],
            },
            kb_id="6e149b78cd22477ead4b1661032c364f",
            questions_per_doc=1,
            min_chars=20,
        )
        self.assertEqual(
            [item["id"] for item in items],
            ["KB6E-D001-Q01", "KB6E-D002-Q01"],
        )

    def test_build_draft_items_skips_documents_without_usable_chunks(self):
        script = load_script()
        items = script.build_draft_items(
            chunks_by_doc={
                "doc-c": [self.chunks[3]],
            },
            kb_id="6e149b78cd22477ead4b1661032c364f",
            questions_per_doc=1,
            min_chars=20,
        )
        self.assertEqual(items, [])

    def test_build_draft_items_can_attach_preview_metadata(self):
        script = load_script()
        items = script.build_draft_items(
            chunks_by_doc={
                "doc-a": [self.chunks[0]],
            },
            kb_id="6e149b78cd22477ead4b1661032c364f",
            questions_per_doc=1,
            min_chars=20,
            content_preview_chars=12,
        )
        self.assertEqual(items[0]["_draft_metadata"]["content_preview"], "This chunk e")

    def test_build_kb_prefix_uses_kb_id_start(self):
        script = load_script()
        self.assertEqual(
            script.build_kb_prefix("6e149b78cd22477ead4b1661032c364f"),
            "KB6E",
        )

    def test_build_summary_counts_documents_and_items(self):
        script = load_script()
        summary = script.build_summary(
            kb_id="6e149b78cd22477ead4b1661032c364f",
            chunks=[{"chunk_id": "c1"}, {"chunk_id": "c2"}],
            items=[{"id": "KB6E-D001-Q01"}],
            documents_seen=2,
            documents_used=1,
            output="exports/draft.json",
        )
        self.assertEqual(summary["draft_items"], 1)
        self.assertEqual(summary["documents_seen"], 2)
        self.assertEqual(summary["documents_used"], 1)

    def test_parser_help_mentions_required_kb_and_output_args(self):
        script = load_script()
        help_text = script.build_parser().format_help()
        self.assertIn("--kb-id", help_text)
        self.assertIn("--output", help_text)
        self.assertIn("--include-content-preview", help_text)
        self.assertIn(
            "Build eval annotation drafts from an existing knowledge base",
            help_text,
        )


if __name__ == "__main__":
    unittest.main()

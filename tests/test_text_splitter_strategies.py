import unittest

from langchain_core.documents import Document

from app.utils.text_splitter import TextSplitter


class TextSplitterStrategiesTest(unittest.TestCase):
    def test_uses_english_punctuation_separators(self):
        splitter = TextSplitter(strategy="blind")
        self.assertEqual(
            splitter.separators,
            ["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        )

    def test_rejects_semantic_strategy(self):
        with self.assertRaises(ValueError):
            TextSplitter(strategy="semantic")

    def test_blind_and_structure_keep_metadata_shape(self):
        docs = [
            Document(
                page_content=" Notes.\n.\n\n Notes.\n.",
                metadata={"file_type": "txt"},
            )
        ]
        for strategy in ("blind", "structure"):
            splitter = TextSplitter(
                strategy=strategy,
                auto_tune=False,
                chunk_size=480,
                chunk_overlap=60,
            )
            chunks = splitter.split_documents(docs, doc_id=f"doc_{strategy}")
            self.assertTrue(chunks)
            for chunk in chunks:
                metadata = chunk["metadata"]
                self.assertIn("chunk_level", metadata)
                self.assertIn("parent_chunk_id", metadata)
                self.assertIn("chunk_strategy", metadata)
                self.assertIn("effective_child_chunk_size", metadata)
                self.assertIn("effective_child_chunk_overlap", metadata)

    def test_short_parent_degrades_to_standard_without_children(self):
        docs = [
            Document(
                page_content="A short paragraph with limited content.",
                metadata={"file_type": "txt"},
            )
        ]
        splitter = TextSplitter(auto_tune=False, chunk_size=480, chunk_overlap=60)
        chunks = splitter.split_documents(docs, doc_id="doc_std")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["metadata"].get("chunk_level"), "standard")

    def test_child_chunks_must_not_equal_parent(self):
        docs = [
            Document(
                page_content=(
                    "First sentence explains the system design. "
                    "Second sentence explains retrieval flow. "
                    "Third sentence explains evaluation method. "
                    "Fourth sentence explains deployment notes."
                ),
                metadata={"file_type": "txt"},
            )
        ]
        splitter = TextSplitter(auto_tune=False, chunk_size=180, chunk_overlap=20)
        chunks = splitter.split_documents(docs, doc_id="doc_pc")
        parents = [c for c in chunks if c["metadata"].get("chunk_level") == "parent"]
        children = [c for c in chunks if c["metadata"].get("chunk_level") == "child"]
        for child in children:
            parent_id = child["metadata"].get("parent_chunk_id")
            parent = next((p for p in parents if p["id"] == parent_id), None)
            self.assertIsNotNone(parent)
            self.assertIn(child["text"], parent["text"])
            self.assertNotEqual(child["text"], parent["text"])

    def test_child_chunks_prefer_sentence_ending_boundaries(self):
        sentence = "Sentence is complete and should end with punctuation."
        docs = [
            Document(
                page_content=" ".join([sentence] * 80),
                metadata={"file_type": "txt"},
            )
        ]
        splitter = TextSplitter(auto_tune=False, chunk_size=420, chunk_overlap=10)
        chunks = splitter.split_documents(docs, doc_id="doc_sentence")
        children = [c for c in chunks if c["metadata"].get("chunk_level") == "child"]
        self.assertTrue(children)
        for child in children:
            self.assertIn(child["text"][-1], ".!?。！？")

    def test_overlong_sentence_splits_on_spaces_without_breaking_words(self):
        anchor = "supercalifragilisticexpialidocious"
        long_sentence = " ".join([anchor] * 220)
        splitter = TextSplitter(auto_tune=False, chunk_size=240, chunk_overlap=0)
        chunks = splitter.split_documents(
            [Document(page_content=long_sentence, metadata={"file_type": "txt"})],
            doc_id="doc_overlong",
        )
        children = [c for c in chunks if c["metadata"].get("chunk_level") == "child"]
        if not children:
            children = [c for c in chunks if c["metadata"].get("chunk_level") == "standard"]
        self.assertTrue(children)
        for child in children:
            for token in child["text"].split():
                if token != anchor:
                    continue
                self.assertEqual(token, anchor)


if __name__ == "__main__":
    unittest.main()

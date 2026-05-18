import unittest

from langchain_core.documents import Document

from app.utils.text_splitter import TextSplitter


class TextSplitterStrategiesTest(unittest.TestCase):
    def test_rejects_semantic_strategy(self):
        with self.assertRaises(ValueError):
            TextSplitter(strategy="semantic")

    def test_blind_and_structure_keep_metadata_shape(self):
        docs = [
            Document(
                page_content="第一节 说明。\n这是第一段。\n\n第二节 说明。\n这是第二段。",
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


if __name__ == "__main__":
    unittest.main()

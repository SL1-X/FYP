import unittest

from langchain_core.documents import Document

from app.utils.text_splitter import TextSplitter


class TestParentChildDedup(unittest.TestCase):
    def test_parent_shorter_than_threshold_is_standard(self):
        splitter = TextSplitter(auto_tune=False, chunk_size=500, chunk_overlap=50)
        docs = [Document(page_content="Only one short paragraph.", metadata={"file_type": "txt"})]
        chunks = splitter.split_documents(docs, doc_id="doc_short")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["metadata"].get("chunk_level"), "standard")

    def test_single_child_parent_is_downgraded_to_standard(self):
        splitter = TextSplitter(auto_tune=False, chunk_size=320, chunk_overlap=20)
        text = (
            "This paragraph has one complete sentence with enough words to avoid trivial filtering "
            "but not enough content to form multiple child chunks."
        )
        chunks = splitter.split_documents(
            [Document(page_content=text, metadata={"file_type": "txt"})],
            doc_id="doc_single_child",
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["metadata"].get("chunk_level"), "standard")

    def test_no_child_identical_to_parent_after_split(self):
        splitter = TextSplitter(auto_tune=False, chunk_size=220, chunk_overlap=20)
        text = (
            "Sentence one introduces context. Sentence two expands analysis. "
            "Sentence three provides constraints. Sentence four lists assumptions. "
            "Sentence five concludes with expected outcomes."
        )
        chunks = splitter.split_documents(
            [Document(page_content=text, metadata={"file_type": "txt"})],
            doc_id="doc_equal_guard",
        )
        parents = {c["id"]: c["text"] for c in chunks if c["metadata"].get("chunk_level") == "parent"}
        for chunk in chunks:
            if chunk["metadata"].get("chunk_level") != "child":
                continue
            parent_text = parents.get(chunk["metadata"].get("parent_chunk_id"), "")
            self.assertIn(chunk["text"], parent_text)
            self.assertNotEqual(chunk["text"], parent_text)


if __name__ == "__main__":
    unittest.main()

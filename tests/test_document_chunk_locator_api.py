import unittest
from types import SimpleNamespace
from unittest.mock import patch

from flask import Flask

from app.blueprints.document import bp as document_bp


def _build_test_app():
    app = Flask(__name__)
    app.register_blueprint(document_bp)
    app.config["TESTING"] = True
    return app


class TestDocumentChunkLocatorApi(unittest.TestCase):
    def setUp(self):
        self.app = _build_test_app()
        self.client = self.app.test_client()

    @patch("app.blueprints.document.vector_service.similarity_search_with_score")
    @patch("app.blueprints.document.kb_service.get_by_id")
    @patch("app.blueprints.document.document_service.get_by_id")
    @patch("app.blueprints.document.get_current_user_or_error")
    def test_locator_api_returns_chunk_location_payload(
        self,
        mock_current_user,
        mock_get_doc,
        mock_get_kb,
        mock_similarity_search,
    ):
        mock_current_user.return_value = ({"id": "user-1"}, None)
        mock_get_doc.return_value = SimpleNamespace(
            id="doc-1", kb_id="kb-1", name="paper.pdf", file_type="pdf"
        )
        mock_get_kb.return_value = {"id": "kb-1", "user_id": "user-1"}
        chunks = [
            SimpleNamespace(
                page_content="chunk one",
                metadata={"id": "doc-1_c1", "chunk_index": 0, "page": 2, "chunk_level": "child"},
            ),
            SimpleNamespace(
                page_content="chunk two",
                metadata={
                    "id": "doc-1_c2",
                    "chunk_index": 1,
                    "page": 3,
                    "chunk_level": "child",
                    "h1": "Intro",
                    "h2": "Method",
                    "section_title": "Method section",
                    "parent_chunk_id": "doc-1_p0",
                },
            ),
            SimpleNamespace(
                page_content="chunk three",
                metadata={"id": "doc-1_c3", "chunk_index": 2, "page": 4, "chunk_level": "child"},
            ),
        ]
        mock_similarity_search.return_value = [(chunk, 0.1) for chunk in chunks]

        response = self.client.get("/api/v1/documents/doc-1/chunks/doc-1_c2/locator")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["code"], 200)
        data = payload["data"]
        self.assertEqual(data["document"]["doc_id"], "doc-1")
        self.assertEqual(data["document"]["doc_name"], "paper.pdf")
        self.assertEqual(data["location"]["page"], 3)
        self.assertEqual(data["location"]["chunk_index"], 1)
        self.assertEqual(data["location"]["h1"], "Intro")
        self.assertEqual(data["chunk"]["chunk_id"], "doc-1_c2")
        self.assertEqual(data["chunk"]["content"], "chunk two")
        self.assertEqual(data["context"]["prev_content"], "chunk one")
        self.assertEqual(data["context"]["next_content"], "chunk three")
        self.assertEqual(data["jump_url"], "/documents/doc-1/chunks?focus=doc-1_c2")

    @patch("app.blueprints.document.vector_service.similarity_search_with_score")
    @patch("app.blueprints.document.kb_service.get_by_id")
    @patch("app.blueprints.document.document_service.get_by_id")
    @patch("app.blueprints.document.get_current_user_or_error")
    def test_locator_api_returns_404_when_chunk_missing(
        self,
        mock_current_user,
        mock_get_doc,
        mock_get_kb,
        mock_similarity_search,
    ):
        mock_current_user.return_value = ({"id": "user-1"}, None)
        mock_get_doc.return_value = SimpleNamespace(
            id="doc-1", kb_id="kb-1", name="paper.pdf", file_type="pdf"
        )
        mock_get_kb.return_value = {"id": "kb-1", "user_id": "user-1"}
        mock_similarity_search.return_value = [
            (SimpleNamespace(page_content="chunk one", metadata={"id": "doc-1_c1", "chunk_index": 0}), 0.1)
        ]

        response = self.client.get("/api/v1/documents/doc-1/chunks/doc-1_c9/locator")
        self.assertEqual(response.status_code, 404)
        payload = response.get_json()
        self.assertEqual(payload["code"], 404)
        self.assertEqual(payload["message"], "Chunk not found")

    @patch("app.blueprints.document.kb_service.get_by_id")
    @patch("app.blueprints.document.document_service.get_by_id")
    @patch("app.blueprints.document.get_current_user_or_error")
    def test_locator_api_rejects_unauthorized_user(
        self,
        mock_current_user,
        mock_get_doc,
        mock_get_kb,
    ):
        mock_current_user.return_value = ({"id": "user-1"}, None)
        mock_get_doc.return_value = SimpleNamespace(
            id="doc-1", kb_id="kb-1", name="paper.pdf", file_type="pdf"
        )
        mock_get_kb.return_value = {"id": "kb-1", "user_id": "owner-2"}

        response = self.client.get("/api/v1/documents/doc-1/chunks/doc-1_c1/locator")
        self.assertEqual(response.status_code, 403)
        payload = response.get_json()
        self.assertEqual(payload["code"], 403)
        self.assertIn("Unauthorized access", payload["message"])


if __name__ == "__main__":
    unittest.main()

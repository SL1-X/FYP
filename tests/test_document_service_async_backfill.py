import io
import sys
import types
import unittest
from unittest.mock import patch

from flask import Flask
from langchain_core.documents import Document
from PIL import Image

from app.utils.document_loader import ExtractedImageAsset

fake_vector_module = types.ModuleType("app.services.vector_service")


class _FakeVectorService:
    def add_documents(self, *args, **kwargs):
        _ = (args, kwargs)

    def similarity_search_with_score(self, *args, **kwargs):
        _ = (args, kwargs)
        return []


fake_vector_module.vector_service = _FakeVectorService()
sys.modules.setdefault("app.services.vector_service", fake_vector_module)

from app.services.document_service import DocumentService


class TestDocumentServiceAsyncBackfill(unittest.TestCase):
    def setUp(self):
        self.service = DocumentService()

    def _make_png(self, size=(256, 256)):
        image = Image.new("RGB", size=size, color=(200, 200, 200))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()

    def test_build_page_to_meta_uses_setdefault(self):
        chunks = [
            Document(page_content="a", metadata={"page": 1, "h1": "first"}),
            Document(page_content="b", metadata={"page": 1, "h1": "second"}),
            Document(page_content="c", metadata={"page": 2, "h1": "third"}),
        ]
        page_to_meta = self.service._build_page_to_meta(chunks)
        self.assertEqual(page_to_meta[1]["h1"], "first")
        self.assertEqual(page_to_meta[2]["h1"], "third")

    def test_prepend_section_path_inserts_prefix_once(self):
        text = "Although the system ensures traceability."
        meta = {"section_title": "6. Limited Explanation for Complex Queries"}
        out = self.service._prepend_section_path(text, meta)
        self.assertTrue(out.startswith("[所属章节：6. Limited Explanation for Complex Queries]"))
        out2 = self.service._prepend_section_path(out, meta)
        self.assertEqual(out, out2)

    def test_backfill_skip_image_does_not_insert(self):
        app = Flask(__name__)
        image_asset = ExtractedImageAsset(
            source="a.pdf",
            page_num=1,
            image_bytes=self._make_png(),
            image_ext="png",
            width=256,
            height=256,
            image_index=0,
        )
        with patch(
            "app.services.document_service.DocumentService._call_vlm_with_single_retry",
            return_value="SKIP_IMAGE",
        ), patch(
            "app.services.document_service.vector_service.add_documents"
        ) as mock_add:
            self.service._run_async_image_backfill(
                app,
                collection_name="kb_demo",
                doc_id="doc1",
                doc_name="a.pdf",
                source="a.pdf",
                images=[image_asset],
                page_to_meta={1: {"source": "a.pdf", "h1": "Intro"}},
                fallback_meta={"source": "a.pdf"},
            )
        mock_add.assert_not_called()

    def test_backfill_adds_image_caption_chunk_without_vector_query(self):
        app = Flask(__name__)
        image_asset = ExtractedImageAsset(
            source="a.pdf",
            page_num=3,
            image_bytes=self._make_png(),
            image_ext="png",
            width=256,
            height=256,
            image_index=1,
        )
        with patch(
            "app.services.document_service.DocumentService._call_vlm_with_single_retry",
            return_value="A pipeline diagram with three stages.",
        ), patch("app.services.document_service.vector_service.add_documents") as mock_add, patch(
            "app.services.document_service.vector_service.similarity_search_with_score"
        ) as mock_search:
            self.service._run_async_image_backfill(
                app,
                collection_name="kb_demo",
                doc_id="doc2",
                doc_name="a.pdf",
                source="a.pdf",
                images=[image_asset],
                page_to_meta={3: {"source": "a.pdf", "h1": "System", "h2": "Flow"}},
                fallback_meta={"source": "a.pdf", "h1": "Fallback"},
            )

        mock_search.assert_not_called()
        mock_add.assert_called_once()
        kwargs = mock_add.call_args.kwargs
        added_docs = kwargs["documents"]
        self.assertEqual(len(added_docs), 1)
        added = added_docs[0]
        self.assertTrue(added.page_content.startswith("[Image on Page 3]:"))
        self.assertEqual(added.metadata.get("chunk_type"), "image_caption")
        self.assertEqual(added.metadata.get("page"), 3)
        self.assertEqual(added.metadata.get("h1"), "System")

    def test_backfill_timeout_second_try_skips_and_finishes(self):
        app = Flask(__name__)
        image_asset = ExtractedImageAsset(
            source="a.pdf",
            page_num=5,
            image_bytes=self._make_png(),
            image_ext="png",
            width=256,
            height=256,
            image_index=2,
        )
        with patch(
            "app.services.document_service.DocumentService._call_vlm_with_single_retry",
            side_effect=TimeoutError("timeout"),
        ), patch("app.services.document_service.vector_service.add_documents") as mock_add, patch.object(
            app.logger, "info"
        ) as mock_app_info:
            self.service._run_async_image_backfill(
                app,
                collection_name="kb_demo",
                doc_id="doc_timeout",
                doc_name="timeout.pdf",
                source="timeout.pdf",
                images=[image_asset],
                page_to_meta={5: {"source": "timeout.pdf"}},
                fallback_meta={"source": "timeout.pdf"},
            )
        mock_add.assert_not_called()
        self.assertTrue(
            any(
                call.args
                and str(call.args[0]).startswith("Image backfill FINISHED for %s.")
                and len(call.args) > 1
                and call.args[1] == "timeout.pdf"
                for call in mock_app_info.call_args_list
            )
        )

    def test_backfill_crash_still_logs_finished(self):
        app = Flask(__name__)
        image_asset = ExtractedImageAsset(
            source="a.pdf",
            page_num=3,
            image_bytes=self._make_png(),
            image_ext="png",
            width=256,
            height=256,
            image_index=1,
        )
        with patch(
            "app.services.document_service.DocumentService._call_vlm_with_single_retry",
            return_value="ok caption",
        ), patch(
            "app.services.document_service.vector_service.add_documents",
            side_effect=RuntimeError("db down"),
        ), patch.object(app.logger, "error") as mock_app_error, patch.object(
            app.logger, "info"
        ) as mock_app_info:
            self.service._run_async_image_backfill(
                app,
                collection_name="kb_demo",
                doc_id="doc_crash",
                doc_name="crash.pdf",
                source="crash.pdf",
                images=[image_asset],
                page_to_meta={3: {"source": "crash.pdf"}},
                fallback_meta={"source": "crash.pdf"},
            )
        self.assertTrue(mock_app_error.called)
        self.assertTrue(
            any(
                call.args
                and str(call.args[0]).startswith("Image backfill FINISHED for %s.")
                and len(call.args) > 1
                and call.args[1] == "crash.pdf"
                for call in mock_app_info.call_args_list
            )
        )

    def test_call_vlm_with_single_retry_after_timeout_then_success(self):
        first = TimeoutError("timeout")
        with patch(
            "app.services.document_service.vlm_client.describe_image",
            side_effect=[first, "final caption"],
        ) as mock_describe, patch("app.services.document_service.time.sleep") as mock_sleep:
            result = self.service._call_vlm_with_single_retry(
                Image.new("RGB", (256, 256), color=(0, 0, 0)),
                page_num=9,
            )
        self.assertEqual(result, "final caption")
        self.assertEqual(mock_describe.call_count, 2)
        self.assertEqual(mock_sleep.call_count, 1)

    def test_call_vlm_with_single_retry_timeout_twice_raises(self):
        with patch(
            "app.services.document_service.vlm_client.describe_image",
            side_effect=[TimeoutError("timeout1"), TimeoutError("timeout2")],
        ), patch("app.services.document_service.time.sleep") as mock_sleep:
            with self.assertRaises(TimeoutError):
                self.service._call_vlm_with_single_retry(
                    Image.new("RGB", (256, 256), color=(0, 0, 0)),
                    page_num=9,
                )
        self.assertEqual(mock_sleep.call_count, 1)


if __name__ == "__main__":
    unittest.main()

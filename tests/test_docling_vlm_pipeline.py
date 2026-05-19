import unittest
from unittest.mock import patch

from app.config import Config
from app.utils.document_loader import DocumentLoader
from app.utils.vlm_client import VLMClient, is_informative_image, is_valid_chart


class _FakeImage:
    size = (256, 256)

    def save(self, buf, format="PNG"):
        _ = format
        buf.write(b"fake-png-bytes")


class _FakePdfPage:
    def __init__(self, text: str):
        self._text = text

    def get_text(self):
        return self._text


class _FakePdf:
    def __init__(self, page_texts):
        self._pages = [_FakePdfPage(t) for t in page_texts]

    def __len__(self):
        return len(self._pages)

    def __getitem__(self, idx):
        return self._pages[idx]

    def __iter__(self):
        return iter(self._pages)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        _ = (exc_type, exc, tb)
        return False


class _FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.last_kwargs = None

    def create(self, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class _FakeClient:
    def __init__(self, completions):
        self.chat = type("Chat", (), {"completions": completions})()


def _build_response(text: str):
    message = type("Msg", (), {"content": text})()
    choice = type("Choice", (), {"message": message})()
    return type("Resp", (), {"choices": [choice]})()


class TestDoclingVlmPipeline(unittest.TestCase):
    def test_flatten_headings_to_three_levels(self):
        self.assertEqual(DocumentLoader._flatten_headings(["A"]), ("A", "", ""))
        self.assertEqual(DocumentLoader._flatten_headings(["A", "B"]), ("A", "B", ""))
        self.assertEqual(
            DocumentLoader._flatten_headings(["A", "B", "C", "D"]), ("A", "B", "C")
        )

    def test_is_informative_image_heuristics(self):
        tiny = type("Img", (), {"size": (100, 100)})()
        wide = type("Img", (), {"size": (2000, 100)})()
        normal = type("Img", (), {"size": (800, 600)})()
        self.assertFalse(is_informative_image(tiny))
        self.assertFalse(is_informative_image(wide))
        self.assertTrue(is_informative_image(normal))
        self.assertEqual(is_valid_chart(normal), is_informative_image(normal))

    def test_vlm_retry_on_retryable_error_then_success(self):
        completions = _FakeCompletions(
            [
                TimeoutError("timeout"),
                TimeoutError("timeout2"),
                _build_response("Chart description"),
            ]
        )
        client = VLMClient(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model_name="llama3.2-vision",
        )
        client._client = _FakeClient(completions)

        text = client.describe_image(_FakeImage(), max_retries=2)
        self.assertEqual(text, "Chart description")
        self.assertEqual(completions.calls, 3)

    def test_vlm_no_retry_on_non_retryable_error(self):
        completions = _FakeCompletions([ValueError("bad request")])
        client = VLMClient(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model_name="llama3.2-vision",
        )
        client._client = _FakeClient(completions)

        with self.assertRaises(ValueError):
            client.describe_image(_FakeImage(), max_retries=2)
        self.assertEqual(completions.calls, 1)

    def test_vlm_passes_hard_timeout_to_http_call(self):
        completions = _FakeCompletions([_build_response("ok")])
        client = VLMClient(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model_name="llama3.2-vision",
        )
        client._client = _FakeClient(completions)

        text = client.describe_image(
            _FakeImage(),
            max_retries=0,
            request_timeout_seconds=60,
        )
        self.assertEqual(text, "ok")
        self.assertEqual(completions.last_kwargs.get("timeout"), 60)

    def test_is_text_heavy_pdf_threshold(self):
        with patch(
            "app.utils.document_loader.fitz.open",
            return_value=_FakePdf(["A" * 150, "B" * 120]),
        ):
            self.assertTrue(
                DocumentLoader._is_text_heavy_pdf(
                    "/tmp/demo.pdf", sniff_pages=2, min_chars_per_page=100
                )
            )
        with patch(
            "app.utils.document_loader.fitz.open",
            return_value=_FakePdf(["A" * 20, "B" * 30]),
        ):
            self.assertFalse(
                DocumentLoader._is_text_heavy_pdf(
                    "/tmp/demo.pdf", sniff_pages=2, min_chars_per_page=100
                )
            )

    def test_load_pdf_routes_text_heavy_to_pymupdf_fast_lane(self):
        with patch.object(Config, "PDF_SNIFF_PAGES", 2), patch.object(
            Config, "PDF_SNIFF_TEXT_CHAR_THRESHOLD", 100
        ), patch.object(
            DocumentLoader, "_is_text_heavy_pdf", return_value=True
        ), patch.object(
            DocumentLoader, "_load_pdf_with_pymupdf", return_value=["pymupdf-ok"]
        ) as mock_pymupdf, patch.object(
            DocumentLoader, "_load_pdf_with_docling", return_value=["docling-ok"]
        ) as mock_docling:
            out = DocumentLoader.load_pdf(b"fake-pdf-bytes")
            self.assertEqual(out, ["pymupdf-ok"])
            self.assertTrue(mock_pymupdf.called)
            mock_docling.assert_not_called()

    def test_load_pdf_routes_scanned_to_docling_with_ocr(self):
        with patch.object(Config, "PDF_SNIFF_PAGES", 2), patch.object(
            Config, "PDF_SNIFF_TEXT_CHAR_THRESHOLD", 100
        ), patch.object(
            DocumentLoader, "_is_text_heavy_pdf", return_value=False
        ), patch.object(
            DocumentLoader, "_load_pdf_with_docling", return_value=["docling-ok"]
        ) as mock_docling:
            out = DocumentLoader.load_pdf(b"fake-pdf-bytes")
            self.assertEqual(out, ["docling-ok"])
            self.assertEqual(mock_docling.call_args.kwargs.get("do_ocr"), True)

    def test_load_pdf_fallback_to_pymupdf_with_english_warning(self):
        with patch.object(
            Config, "PDF_SNIFF_PAGES", 2
        ), patch.object(
            Config, "PDF_SNIFF_TEXT_CHAR_THRESHOLD", 100
        ), patch.object(
            DocumentLoader, "_is_text_heavy_pdf", return_value=False
        ), patch.object(
            DocumentLoader,
            "_load_pdf_with_docling",
            side_effect=RuntimeError("docling failed"),
        ), patch.object(
            DocumentLoader,
            "_load_pdf_with_pymupdf",
            return_value=["fallback-ok"],
        ), patch("app.utils.document_loader.logger.warning") as mock_warning:
            out = DocumentLoader.load_pdf(b"fake-pdf-bytes")
            self.assertEqual(out, ["fallback-ok"])
            self.assertTrue(mock_warning.called)
            msg = mock_warning.call_args.args[0]
            self.assertIn("Docling parsing failed for %s.", msg)
            self.assertIn(
                "Falling back to PyMuPDF. Structural metadata (h1/h2/h3) will be empty.",
                msg,
            )

    def test_pymupdf_metadata_contract(self):
        with patch(
            "app.utils.document_loader.fitz.open",
            return_value=_FakePdf(
                [
                    "School of Computer Sciences\nThis is page one content with enough text.",
                    "This is page two content with enough text for splitting.",
                ]
            ),
        ):
            docs = DocumentLoader._load_pdf_with_pymupdf("/tmp/demo.pdf")
        self.assertTrue(docs)
        for doc in docs:
            self.assertIn("source", doc.metadata)
            self.assertIn("h1", doc.metadata)
            self.assertIn("h2", doc.metadata)
            self.assertIn("h3", doc.metadata)
            self.assertEqual(doc.metadata.get("h1"), "")
            self.assertEqual(doc.metadata.get("h2"), "")
            self.assertEqual(doc.metadata.get("h3"), "")
            self.assertEqual(doc.metadata.get("parser_backend"), "pymupdf")

    def test_pymupdf_filters_known_header_footer_lines(self):
        with patch(
            "app.utils.document_loader.fitz.open",
            return_value=_FakePdf(
                [
                    (
                        "CAT405 System Requirements and Design Report Academic Session: 2025/2026\n"
                        "This is the actual body paragraph for retrieval.\n"
                        "CAT405 System Requirements and Design Report"
                    )
                ]
            ),
        ):
            docs = DocumentLoader._load_pdf_with_pymupdf("/tmp/demo.pdf")
        self.assertTrue(docs)
        content = "\n".join(doc.page_content for doc in docs)
        self.assertNotIn("CAT405 System Requirements", content)
        self.assertIn("actual body paragraph", content)

    def test_pdf_fallback_drops_short_numeric_only_chunk(self):
        docs = DocumentLoader._split_text_for_pdf_fallback(
            "21",
            "demo.pdf",
            page_num=1,
        )
        self.assertEqual(docs, [])


if __name__ == "__main__":
    unittest.main()

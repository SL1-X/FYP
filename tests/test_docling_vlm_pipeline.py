import unittest
from unittest.mock import patch

from app.config import Config
from app.utils.document_loader import DocumentLoader
from app.utils.vlm_client import VLMClient, is_valid_chart


class _FakeImage:
    size = (256, 256)

    def save(self, buf, format="PNG"):
        _ = format
        buf.write(b"fake-png-bytes")


class _FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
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

    def test_is_valid_chart_heuristics(self):
        tiny = type("Img", (), {"size": (100, 200)})()
        wide = type("Img", (), {"size": (2000, 100)})()
        normal = type("Img", (), {"size": (800, 600)})()
        self.assertFalse(is_valid_chart(tiny))
        self.assertFalse(is_valid_chart(wide))
        self.assertTrue(is_valid_chart(normal))

    def test_vlm_retry_on_retryable_error_then_success(self):
        completions = _FakeCompletions(
            [
                TimeoutError("timeout"),
                TimeoutError("timeout2"),
                _build_response("图表描述"),
            ]
        )
        client = VLMClient(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model_name="llama3.2-vision",
        )
        client._client = _FakeClient(completions)

        text = client.describe_image(_FakeImage(), max_retries=2)
        self.assertEqual(text, "图表描述")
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

    def test_load_pdf_fallback_to_pdfplumber(self):
        with patch.object(Config, "DOC_PARSER_BACKEND", "docling"), patch.object(
            Config, "DOC_PARSER_FALLBACK", "pdfplumber"
        ), patch.object(
            DocumentLoader,
            "_load_pdf_with_docling",
            side_effect=RuntimeError("docling failed"),
        ), patch.object(
            DocumentLoader,
            "_load_pdf_with_pdfplumber",
            return_value=["fallback-ok"],
        ):
            out = DocumentLoader.load_pdf(b"fake-pdf-bytes")
            self.assertEqual(out, ["fallback-ok"])


if __name__ == "__main__":
    unittest.main()

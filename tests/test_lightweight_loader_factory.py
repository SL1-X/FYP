import os
import tempfile
import types
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from app.services.parser_service import ParserService
from app.utils.document_loader import ExtractedImageAsset, PdfLoadResult
from app.utils.lightweight_loader import LightweightStructuralLoader
from app.utils.loader_factory import (
    DocumentLoaderFactory,
    VisionEnrichedStructuralLoaderAdapter,
)


class _FakeLightLoader:
    def __init__(self, should_raise=False):
        self.calls = []
        self.should_raise = should_raise

    def load_and_split(self, file_path):
        self.calls.append(file_path)
        if self.should_raise:
            raise RuntimeError("boom")
        return ["ok"]


class TestLightweightLoaderFactory(unittest.TestCase):
    def test_lightweight_loader_uses_english_punctuation_separators(self):
        loader = LightweightStructuralLoader()
        self.assertEqual(
            loader._stage2_splitter._separators,
            ["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        )

    def test_factory_routes_by_extension(self):
        self.assertIsInstance(
            DocumentLoaderFactory.get_loader("/tmp/demo.pdf"),
            VisionEnrichedStructuralLoaderAdapter,
        )
        self.assertIsInstance(
            DocumentLoaderFactory.get_loader("/tmp/demo.docx"),
            LightweightStructuralLoader,
        )
        self.assertIsInstance(
            DocumentLoaderFactory.get_loader("/tmp/demo.csv"),
            LightweightStructuralLoader,
        )
        with self.assertRaises(ValueError):
            DocumentLoaderFactory.get_loader("/tmp/demo.exe")

    def test_text_loader_encoding_fallback_and_flat_metadata(self):
        loader = LightweightStructuralLoader()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".md", mode="wb") as tmp:
            long_text = ("# H1\n## H2\n### H3\n" + ("English content, chunking test." * 200)).encode(
                "utf-8"
            )
            tmp.write(long_text)
            path = tmp.name
        try:
            with patch("app.utils.lightweight_loader.detect", return_value={"encoding": "fake-enc"}):
                docs = loader.load_and_split(path)
            self.assertTrue(docs)
            for doc in docs:
                self.assertIn("h1", doc.metadata)
                self.assertIn("h2", doc.metadata)
                self.assertIn("h3", doc.metadata)
                self.assertIn("source", doc.metadata)
                self.assertFalse(any(isinstance(v, dict) for v in doc.metadata.values()))
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_office_loader_with_mock_markitdown(self):
        fake_module = types.ModuleType("markitdown")

        class _Result:
            text_content = "# \n## \n### \n" + ("Office content." * 180)

        class _MarkItDown:
            def convert(self, file_path):
                _ = file_path
                return _Result()

        fake_module.MarkItDown = _MarkItDown
        loader = LightweightStructuralLoader()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx", mode="wb") as tmp:
            tmp.write(b"fake-docx")
            path = tmp.name
        try:
            with patch.dict("sys.modules", {"markitdown": fake_module}):
                docs = loader.load_and_split(path)
            self.assertTrue(docs)
            self.assertTrue(all("h1" in doc.metadata for doc in docs))
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_loader_returns_empty_on_broken_file(self):
        loader = LightweightStructuralLoader()
        docs = loader.load_and_split("/no/such/file.md")
        self.assertEqual(docs, [])

    def test_parser_service_always_removes_tempfile(self):
        service = ParserService()
        fake_loader = _FakeLightLoader()
        removed_paths = []

        def fake_remove(path):
            removed_paths.append(path)

        with patch(
            "app.services.parser_service.DocumentLoaderFactory.get_loader",
            return_value=fake_loader,
        ), patch("app.services.parser_service.os.remove", side_effect=fake_remove):
            out = service.parse(b"hello", "md")
            self.assertEqual(out, ["ok"])
        self.assertTrue(removed_paths)

    def test_parser_service_removes_tempfile_on_exception(self):
        service = ParserService()
        fake_loader = _FakeLightLoader(should_raise=True)
        removed_paths = []

        def fake_remove(path):
            removed_paths.append(path)

        with patch(
            "app.services.parser_service.DocumentLoaderFactory.get_loader",
            return_value=fake_loader,
        ), patch("app.services.parser_service.os.remove", side_effect=fake_remove):
            with self.assertRaises(RuntimeError):
                service.parse(b"hello", "md")
        self.assertTrue(removed_paths)

    def test_parser_service_overwrites_source_with_original_filename(self):
        service = ParserService()
        doc = Document(page_content="hello", metadata={"source": "tmpxyz.csv", "h1": ""})
        fake_loader = _FakeLightLoader()

        def fake_load(_path):
            return [doc]

        fake_loader.load_and_split = fake_load
        with patch(
            "app.services.parser_service.DocumentLoaderFactory.get_loader",
            return_value=fake_loader,
        ):
            out = service.parse(b"hello", "csv", original_filename="report.csv")
        self.assertEqual(out[0].metadata.get("source"), "report.csv")

    def test_parser_service_parse_with_assets_for_pdf(self):
        service = ParserService()
        doc = Document(page_content="pdf text", metadata={"source": "tmp.pdf", "page": 1})
        asset = ExtractedImageAsset(
            source="tmp.pdf",
            page_num=1,
            image_bytes=b"123",
            image_ext="png",
            width=200,
            height=200,
            image_index=0,
        )
        with patch(
            "app.services.parser_service.DocumentLoader.load_pdf_from_path",
            return_value=PdfLoadResult(documents=[doc], images=[asset]),
        ):
            result = service.parse_with_assets(
                b"%PDF-1.4",
                "pdf",
                original_filename="final.pdf",
            )
        self.assertEqual(len(result.chunks), 1)
        self.assertEqual(result.chunks[0].metadata.get("source"), "final.pdf")
        self.assertEqual(len(result.pdf_images), 1)
        self.assertEqual(result.pdf_images[0].source, "final.pdf")


if __name__ == "__main__":
    unittest.main()

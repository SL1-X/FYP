import io
import unittest

from app.utils.document_loader import DocumentLoader


class TestPptxLoader(unittest.TestCase):
    def _build_minimal_pptx_bytes(self) -> bytes:
        try:
            from pptx import Presentation
            from pptx.util import Inches
        except Exception as e:
            self.skipTest(f"python-pptx unavailable: {e}")

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        textbox = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(1.5))
        textbox.text_frame.text = "PPTX parser smoke text"
        buf = io.BytesIO()
        prs.save(buf)
        return buf.getvalue()

    def test_load_pptx_extracts_slide_text(self):
        data = self._build_minimal_pptx_bytes()
        docs = DocumentLoader.load_pptx(data)
        self.assertTrue(docs)
        first = docs[0]
        self.assertIn("PPTX parser smoke text", first.page_content)
        self.assertEqual(first.metadata.get("file_type"), "pptx")
        self.assertEqual(first.metadata.get("parser_backend"), "python-pptx")

    def test_load_dispatch_for_pptx(self):
        data = self._build_minimal_pptx_bytes()
        docs = DocumentLoader.load(data, "pptx")
        self.assertTrue(docs)


if __name__ == "__main__":
    unittest.main()


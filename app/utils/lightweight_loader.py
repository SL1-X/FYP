from __future__ import annotations

import logging
import os
import tempfile
from typing import Any

from charset_normalizer import detect
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

logger = logging.getLogger(__name__)


class LightweightStructuralLoader:
    """Lightweight structured loader for non-PDF documents.

    Supported groups:
    - Office: .docx, .xlsx, .pptx (converted to Markdown by MarkItDown)
    - Text: .txt, .md, .csv (decoded by charset detection)

    Output contract:
    - Always return ``list[Document]``.
    - Each document metadata is a flat dict containing:
      ``h1``, ``h2``, ``h3``, ``source``.
    """

    HEADER_MAPPING: list[tuple[str, str]] = [("#", "h1"), ("##", "h2"), ("###", "h3")]
    TEXT_EXTENSIONS: set[str] = {"txt", "md", "csv"}
    OFFICE_EXTENSIONS: set[str] = {"docx", "xlsx", "pptx"}

    def __init__(self) -> None:
        self._stage1_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.HEADER_MAPPING,
            strip_headers=False,
        )
        self._stage2_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
        )

    @staticmethod
    def _extension(file_path: str) -> str:
        return os.path.splitext(file_path)[1].lower().lstrip(".")

    @staticmethod
    def _source_name(file_path: str) -> str:
        return os.path.basename(file_path)

    def _office_to_markdown(self, file_path: str) -> str:
        from markitdown import MarkItDown

        converter = MarkItDown()
        result = converter.convert(file_path)
        text_content = str(getattr(result, "text_content", "") or "").strip()
        if text_content:
            return text_content
        markdown_text = str(getattr(result, "markdown", "") or "").strip()
        return markdown_text

    def _text_to_markdown(self, file_path: str) -> str:
        with open(file_path, "rb") as f:
            raw = f.read()
        info = detect(raw) or {}
        encoding = str(info.get("encoding") or "utf-8").strip() or "utf-8"
        try:
            return raw.decode(encoding)
        except Exception:
            return raw.decode("utf-8", errors="replace")

    def _ensure_flat_metadata(self, metadata: dict[str, Any], source: str) -> dict[str, str]:
        h1 = str(metadata.get("h1", "") or "")
        h2 = str(metadata.get("h2", "") or "")
        h3 = str(metadata.get("h3", "") or "")
        return {
            "h1": h1,
            "h2": h2,
            "h3": h3,
            "source": str(source or ""),
        }

    def _stage1_semantic_split(self, markdown_text: str) -> list[Document]:
        docs = self._stage1_splitter.split_text(markdown_text or "")
        if docs:
            return docs
        text = str(markdown_text or "").strip()
        if not text:
            return []
        return [Document(page_content=text, metadata={})]

    def load_and_split(self, file_path: str) -> list[Document]:
        """Load and split a non-PDF file into structured LangChain Documents.

        Args:
            file_path: Absolute or relative path to a local file.

        Returns:
            List of ``Document``. Any hard failure returns ``[]`` instead of raising.
        """
        ext = self._extension(file_path)
        source = self._source_name(file_path)
        try:
            if ext in self.OFFICE_EXTENSIONS:
                markdown_text = self._office_to_markdown(file_path)
            elif ext in self.TEXT_EXTENSIONS:
                markdown_text = self._text_to_markdown(file_path)
            else:
                raise ValueError(f"Unsupported extension for lightweight loader: {ext}")

            if not str(markdown_text or "").strip():
                return []

            stage1_docs = self._stage1_semantic_split(markdown_text)
            if not stage1_docs:
                return []

            stage2_docs = self._stage2_splitter.split_documents(stage1_docs)
            final_docs: list[Document] = []
            for doc in stage2_docs:
                meta = self._ensure_flat_metadata(dict(doc.metadata or {}), source=source)
                text = str(doc.page_content or "").strip()
                if not text:
                    continue
                final_docs.append(Document(page_content=text, metadata=meta))
            return final_docs
        except Exception as exc:
            logger.error(
                "Failed file=%s ext=%s err=%s",
                file_path,
                ext,
                exc,
            )
            return []


if __name__ == "__main__":
    import textwrap

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    long_paragraph = "." * 140
    content = textwrap.dedent(
        f"""
        # A
        .
        ## A1
        Content.
        ### A1-1
        {long_paragraph}
        ## A2
        {long_paragraph}
        """
    ).strip()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".md", mode="w", encoding="utf-8") as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        loader = LightweightStructuralLoader()
        chunks = loader.load_and_split(tmp_path)
        print(f"Chunk total: {len(chunks)}")
        for idx, chunk in enumerate(chunks[:2], start=1):
            print(f"\n--- Chunk {idx} ---")
            print(chunk.page_content[:350])
            print(chunk.metadata)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

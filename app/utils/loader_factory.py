from __future__ import annotations

import os

from langchain_core.documents import Document

from app.utils.document_loader import DocumentLoader
from app.utils.lightweight_loader import LightweightStructuralLoader
from app.utils.logger import get_logger

logger = get_logger(__name__)


class VisionEnrichedStructuralLoaderAdapter:
    """Adapter for existing PDF pipeline to a unified load_and_split interface."""

    def load_and_split(self, file_path: str) -> list[Document]:
        with open(file_path, "rb") as f:
            file_data = f.read()
        return DocumentLoader.load_pdf(file_data)


class DocumentLoaderFactory:
    """Route file extensions to concrete loader implementations."""

    PDF_EXTENSIONS: set[str] = {"pdf"}
    LIGHT_EXTENSIONS: set[str] = {"docx", "xlsx", "pptx", "txt", "md", "csv"}

    @classmethod
    def get_loader(cls, file_path: str):
        ext = os.path.splitext(file_path)[1].lower().lstrip(".")
        if ext in cls.PDF_EXTENSIONS:
            return VisionEnrichedStructuralLoaderAdapter()
        if ext in cls.LIGHT_EXTENSIONS:
            return LightweightStructuralLoader()
        logger.error("Unsupported file format: ext=%s file=%s", ext, file_path)
        raise ValueError(f"Unsupported file type:  {ext}")

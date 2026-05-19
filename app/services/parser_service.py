from __future__ import annotations

import os
from dataclasses import dataclass, field
from tempfile import NamedTemporaryFile
from typing import Any

from app.utils.document_loader import ExtractedImageAsset, PdfLoadResult, DocumentLoader
from app.utils.loader_factory import DocumentLoaderFactory
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ParseResult:
    chunks: list[Any]
    pdf_images: list[ExtractedImageAsset] = field(default_factory=list)


class ParserService:
    @staticmethod
    def _overwrite_source(chunks, original_filename=None):
        if not original_filename:
            return
        for chunk in chunks or []:
            if getattr(chunk, "metadata", None) is None:
                chunk.metadata = {}
            chunk.metadata["source"] = str(original_filename)

    def parse_with_assets(self, file_data, file_type, original_filename=None) -> ParseResult:
        normalized = str(file_type or "").strip().lower().lstrip(".")
        suffix = f".{normalized}" if normalized else ""
        temp_path = None
        try:
            with NamedTemporaryFile(delete=False, suffix=suffix, mode="wb") as tmp:
                tmp.write(file_data)
                temp_path = tmp.name
            if normalized == "pdf":
                pdf_result = DocumentLoader.load_pdf_from_path(temp_path, return_assets=True)
                if isinstance(pdf_result, PdfLoadResult):
                    chunks = pdf_result.documents
                    images = pdf_result.images
                else:
                    chunks = pdf_result
                    images = []
            else:
                loader = DocumentLoaderFactory.get_loader(temp_path)
                chunks = loader.load_and_split(temp_path)
                images = []
            self._overwrite_source(chunks, original_filename=original_filename)
            if original_filename:
                source_name = str(original_filename)
                for image in images:
                    image.source = source_name
            return ParseResult(chunks=chunks or [], pdf_images=images or [])
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception as e:
                    logger.warning("DeleteFailed path=%s err=%s", temp_path, e)

    def parse(self, file_data, file_type, original_filename=None):
        result = self.parse_with_assets(file_data, file_type, original_filename=original_filename)
        return result.chunks


parser_service = ParserService()

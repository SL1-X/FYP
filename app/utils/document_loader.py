from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from tempfile import NamedTemporaryFile
from typing import Any

import chardet
import fitz
from langchain_community.document_loaders import Docx2txtLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Config
from app.utils.logger import get_logger
from app.utils.vlm_client import is_informative_image, vlm_client

logger = get_logger(__name__)


@dataclass
class ExtractedImageAsset:
    source: str
    page_num: int
    image_bytes: bytes
    image_ext: str
    width: int
    height: int
    image_index: int


@dataclass
class PdfLoadResult:
    documents: list[Document]
    images: list[ExtractedImageAsset]


class DocumentLoader:
    _PDF_FALLBACK_SEPARATORS = ["\n\n", "\n", ".", "!", "?", ",", " ", ""]
    _PDF_FALLBACK_CHUNK_SIZE = 800
    _PDF_FALLBACK_CHUNK_OVERLAP = 150
    _PDF_NOISE_LINE_PATTERNS = [
        re.compile(r"CAT405\s+System\s+Requirements", re.IGNORECASE),
        re.compile(r"Academic\s+Session\s*:\s*\d{4}\s*/\s*\d{4}", re.IGNORECASE),
    ]

    @staticmethod
    def _pre_clean_pdf_text(text: str) -> str:
        normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
        normalized = normalized.replace("\u00a0", " ").replace("\u3000", " ")
        normalized = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", normalized)
        normalized = re.sub(r"[ \t]+", " ", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    @staticmethod
    def _post_clean_pdf_text(text: str) -> str:
        cleaned = text or ""
        cleaned = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", cleaned)
        cleaned = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", cleaned)
        cleaned = re.sub(r"(?<=[A-Za-z0-9,;:])\n(?=[A-Za-z0-9])", " ", cleaned)
        cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
        cleaned = re.sub(r"\n[ \t]+", "\n", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    @staticmethod
    def _is_noise_line(line: str) -> bool:
        txt = str(line or "").strip()
        if not txt:
            return False
        # Header/footer markers from current document batch.
        for pattern in DocumentLoader._PDF_NOISE_LINE_PATTERNS:
            if pattern.search(txt):
                return True
        # Standalone short page-number line.
        if re.fullmatch(r"\d{1,3}", txt):
            return True
        return False

    @staticmethod
    def _strip_pdf_noise_lines(text: str) -> str:
        kept_lines = []
        for line in str(text or "").splitlines():
            if DocumentLoader._is_noise_line(line):
                continue
            kept_lines.append(line)
        return "\n".join(kept_lines).strip()

    @staticmethod
    def _count_effective_text_chars(text: str) -> int:
        return len(re.sub(r"\s+", "", str(text or "")))

    @staticmethod
    def _compose_section_title(h1: str, h2: str, h3: str = "") -> str:
        return " / ".join([x for x in [h1.strip(), h2.strip(), h3.strip()] if x]).strip()

    @staticmethod
    def _is_text_heavy_pdf(
        tmp_path: str,
        sniff_pages: int = 2,
        min_chars_per_page: int = 100,
    ) -> bool:
        sample_pages = max(1, int(sniff_pages or 1))
        threshold = max(1, int(min_chars_per_page or 1))
        try:
            with fitz.open(tmp_path) as doc:
                total_pages = len(doc)
                if total_pages <= 0:
                    return True
                limit = min(total_pages, sample_pages)
                char_counts: list[int] = []
                for idx in range(limit):
                    raw_text = (doc[idx].get_text() or "").strip()
                    char_counts.append(DocumentLoader._count_effective_text_chars(raw_text))
                avg_chars = (sum(char_counts) / len(char_counts)) if char_counts else 0.0
                is_text_heavy = avg_chars > threshold
                logger.info(
                    "PDF preflight sniff pages=%s threshold=%s counts=%s avg=%.2f route=%s",
                    limit,
                    threshold,
                    char_counts,
                    avg_chars,
                    "text-heavy" if is_text_heavy else "scanned",
                )
                return is_text_heavy
        except Exception as e:
            logger.warning("PDF preflight sniff failed, defaulting to text-heavy: %s", e)
            return True

    @staticmethod
    def _ensure_flat_pdf_metadata(
        meta: dict[str, Any] | None,
        source_name: str,
        parser_backend: str,
        *,
        h1: str = "",
        h2: str = "",
        h3: str = "",
    ) -> dict[str, Any]:
        metadata = dict(meta or {})
        metadata["file_type"] = "pdf"
        metadata["parser_backend"] = str(parser_backend or "")
        metadata["source"] = str(source_name or metadata.get("source") or "")
        metadata["h1"] = str(h1 or metadata.get("h1", "") or "")
        metadata["h2"] = str(h2 or metadata.get("h2", "") or "")
        metadata["h3"] = str(h3 or metadata.get("h3", "") or "")
        metadata["section_title"] = DocumentLoader._compose_section_title(
            metadata["h1"],
            metadata["h2"],
            metadata["h3"],
        )
        return metadata

    @staticmethod
    def _split_text_for_pdf_fallback(
        text: str,
        source_name: str,
        *,
        page_num: int | None = None,
        h1: str = "",
        h2: str = "",
        h3: str = "",
    ) -> list[Document]:
        merged = DocumentLoader._post_clean_pdf_text(text)
        if not merged:
            return []
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=DocumentLoader._PDF_FALLBACK_CHUNK_SIZE,
            chunk_overlap=DocumentLoader._PDF_FALLBACK_CHUNK_OVERLAP,
            separators=DocumentLoader._PDF_FALLBACK_SEPARATORS,
            length_function=len,
        )
        docs = splitter.create_documents([merged])
        chunks: list[Document] = []
        for doc in docs:
            content = str(doc.page_content or "").strip()
            if not content:
                continue
            if re.fullmatch(r"\d{1,3}", content):
                continue
            meta = DocumentLoader._ensure_flat_pdf_metadata(
                dict(doc.metadata or {}),
                source_name=source_name,
                parser_backend="pymupdf",
                h1=h1,
                h2=h2,
                h3=h3,
            )
            if page_num is not None:
                meta["page"] = int(page_num)
            chunks.append(Document(page_content=content, metadata=meta))
        return chunks

    @staticmethod
    def _heading_level(line: str) -> tuple[int, str] | None:
        txt = str(line or "").strip()
        if not txt or len(txt) > 140:
            return None
        numbered = re.match(r"^(\d+(?:\.\d+){0,3}\.?)\s+(.+)$", txt)
        if numbered:
            marker = numbered.group(1)
            title = numbered.group(0).strip()
            normalized_marker = marker.rstrip(".")
            depth = normalized_marker.count(".") + 1
            if depth <= 1:
                return 1, title
            return 2, title
        words = txt.split()
        if words:
            upper_ratio = sum(1 for ch in txt if ch.isupper()) / max(
                1, sum(1 for ch in txt if ch.isalpha())
            )
            if len(words) <= 12 and upper_ratio >= 0.8:
                return 1, txt
        if txt.endswith(":") or txt.endswith("："):
            return 2, txt.rstrip(":：").strip()
        return None

    @staticmethod
    def _extract_page_images(
        page: Any,
        pdf_doc: Any,
        *,
        source_name: str,
        page_num: int,
    ) -> list[ExtractedImageAsset]:
        images: list[ExtractedImageAsset] = []
        get_images = getattr(page, "get_images", None)
        extract_image = getattr(pdf_doc, "extract_image", None)
        if not callable(get_images) or not callable(extract_image):
            return images
        seen_xref: set[int] = set()
        image_entries = get_images(full=True) or []
        for image_index, entry in enumerate(image_entries):
            if not entry:
                continue
            try:
                xref = int(entry[0])
            except Exception:
                continue
            if xref <= 0 or xref in seen_xref:
                continue
            seen_xref.add(xref)
            try:
                image_info = extract_image(xref) or {}
                image_bytes = image_info.get("image")
                if not image_bytes:
                    continue
                width = int(image_info.get("width") or 0)
                height = int(image_info.get("height") or 0)
                image_ext = str(image_info.get("ext") or "png").strip() or "png"
                images.append(
                    ExtractedImageAsset(
                        source=source_name,
                        page_num=int(page_num),
                        image_bytes=image_bytes,
                        image_ext=image_ext,
                        width=width,
                        height=height,
                        image_index=image_index,
                    )
                )
            except Exception as e:
                logger.warning(
                    "Failed extracting image source=%s page=%s idx=%s err=%s",
                    source_name,
                    page_num,
                    image_index,
                    e,
                )
                continue
        return images

    @staticmethod
    def _flatten_headings(headings: Any) -> tuple[str, str, str]:
        seq = []
        if headings and isinstance(headings, (list, tuple)):
            for item in headings:
                text = str(item or "").strip()
                if text:
                    seq.append(text)
        seq = seq[:3]
        while len(seq) < 3:
            seq.append("")
        return seq[0], seq[1], seq[2]

    @staticmethod
    def _extract_page_no(meta_obj: Any) -> int | None:
        if meta_obj is None:
            return None
        for key in ("page_no", "page", "page_num"):
            value = getattr(meta_obj, key, None)
            if value is None:
                continue
            try:
                return int(value)
            except Exception:
                continue
        prov = getattr(meta_obj, "prov", None)
        if prov is not None:
            for key in ("page_no", "page"):
                value = getattr(prov, key, None)
                if value is None:
                    continue
                try:
                    return int(value)
                except Exception:
                    continue
        return None

    @staticmethod
    def _iter_chunk_images(chunk: Any):
        """Best-effort extraction of PIL images from docling chunk objects."""
        candidates = []
        meta_obj = getattr(chunk, "meta", None)
        if meta_obj is not None:
            for key in ("images", "picture_items", "figures"):
                value = getattr(meta_obj, key, None)
                if value:
                    if isinstance(value, (list, tuple)):
                        candidates.extend(value)
                    else:
                        candidates.append(value)

        for key in ("images", "picture_items", "figures"):
            value = getattr(chunk, key, None)
            if value:
                if isinstance(value, (list, tuple)):
                    candidates.extend(value)
                else:
                    candidates.append(value)

        for obj in candidates:
            if obj is None:
                continue
            pil = getattr(obj, "pil_image", None) or getattr(obj, "image", None)
            if pil is not None and hasattr(pil, "size"):
                yield pil
                continue
            if isinstance(obj, dict):
                data = obj.get("bytes")
                if data:
                    try:
                        from PIL import Image

                        image = Image.open(io.BytesIO(data))
                        yield image
                    except Exception:
                        continue

    @staticmethod
    def _infer_source_name(doc_obj: Any, tmp_path: str) -> str:
        for key in ("name", "title", "origin"):
            value = getattr(doc_obj, key, None)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return os.path.basename(tmp_path)

    @staticmethod
    def _compose_docling_text(base_text: str, image_descs: list[str]) -> str:
        text = DocumentLoader._post_clean_pdf_text(base_text)
        if not image_descs:
            return text
        appendix = "\n\n" + "\n".join(
            [f"Description: {desc.strip()}" for desc in image_descs if desc.strip()]
        )
        return (text + appendix).strip()

    @staticmethod
    def _load_pdf_with_docling(tmp_path: str, do_ocr: bool = True):
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        try:
            from docling_core.transforms.chunker import HierarchicalChunker
        except Exception:
            from docling.chunking import HierarchicalChunker

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = bool(do_ocr)
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        convert_result = converter.convert(tmp_path)
        dl_doc = getattr(convert_result, "document", convert_result)
        source_name = DocumentLoader._infer_source_name(dl_doc, tmp_path)

        chunker = HierarchicalChunker()
        chunks = list(chunker.chunk(dl_doc))
        documents = []
        for chunk in chunks:
            base_text = str(getattr(chunk, "text", "") or "").strip()
            if not base_text:
                continue

            meta_obj = getattr(chunk, "meta", None)
            h1, h2, h3 = DocumentLoader._flatten_headings(
                getattr(meta_obj, "headings", None)
            )
            page_no = DocumentLoader._extract_page_no(meta_obj)

            image_descs = []
            for image in DocumentLoader._iter_chunk_images(chunk):
                if not is_informative_image(image):
                    continue
                desc = vlm_client.safe_describe_image(image, max_retries=2)
                if desc:
                    image_descs.append(desc)

            page_content = DocumentLoader._compose_docling_text(base_text, image_descs)
            if not page_content:
                continue

            metadata = DocumentLoader._ensure_flat_pdf_metadata(
                {
                    "h1": h1,
                    "h2": h2,
                    "h3": h3,
                    "docling_hierarchical": True,
                    "image_desc_count": len(image_descs),
                },
                source_name=source_name,
                parser_backend="docling",
                h1=h1,
                h2=h2,
                h3=h3,
            )
            if page_no is not None:
                metadata["page"] = page_no

            documents.append(Document(page_content=page_content, metadata=metadata))

        if not documents:
            raise ValueError("Docling did not produce usable text chunks")
        logger.info("Docling loaded %s chunks", len(documents))
        return documents

    @staticmethod
    def _load_pdf_with_pymupdf(
        tmp_path: str,
        *,
        return_assets: bool = False,
    ):
        source_name = os.path.basename(tmp_path)
        documents: list[Document] = []
        extracted_images: list[ExtractedImageAsset] = []
        current_heading_level_1 = ""
        current_heading_level_2 = ""
        with fitz.open(tmp_path) as doc:
            for page_idx, page in enumerate(doc):
                page_num = page_idx + 1
                page_text = DocumentLoader._pre_clean_pdf_text(page.get_text() or "")
                body_lines: list[str] = []
                for line in page_text.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        body_lines.append("")
                        continue
                    if DocumentLoader._is_noise_line(stripped):
                        continue
                    heading_hit = DocumentLoader._heading_level(stripped)
                    if heading_hit:
                        level, heading_text = heading_hit
                        if level <= 1:
                            current_heading_level_1 = heading_text
                            current_heading_level_2 = ""
                        else:
                            current_heading_level_2 = heading_text
                        continue
                    body_lines.append(line)
                body_text = DocumentLoader._strip_pdf_noise_lines(
                    "\n".join(body_lines).strip()
                )
                page_chunks = DocumentLoader._split_text_for_pdf_fallback(
                    body_text,
                    source_name,
                    page_num=page_num,
                    h1=current_heading_level_1,
                    h2=current_heading_level_2,
                    h3="",
                )
                if page_chunks:
                    documents.extend(page_chunks)
                page_images = DocumentLoader._extract_page_images(
                    page,
                    doc,
                    source_name=source_name,
                    page_num=page_num,
                )
                if page_images:
                    extracted_images.extend(page_images)

        logger.info(
            "PyMuPDF loaded chunks=%s images=%s",
            len(documents),
            len(extracted_images),
        )
        if return_assets:
            return PdfLoadResult(documents=documents, images=extracted_images)
        return documents

    @staticmethod
    def load_pdf_from_path(
        tmp_path: str,
        *,
        return_assets: bool = False,
    ):
        sniff_pages = int(getattr(Config, "PDF_SNIFF_PAGES", 2) or 2)
        sniff_threshold = int(
            getattr(Config, "PDF_SNIFF_TEXT_CHAR_THRESHOLD", 100) or 100
        )
        is_text_heavy = DocumentLoader._is_text_heavy_pdf(
            tmp_path,
            sniff_pages=sniff_pages,
            min_chars_per_page=sniff_threshold,
        )
        if is_text_heavy:
            return DocumentLoader._load_pdf_with_pymupdf(
                tmp_path,
                return_assets=return_assets,
            )
        try:
            docs = DocumentLoader._load_pdf_with_docling(tmp_path, do_ocr=True)
            if return_assets:
                return PdfLoadResult(documents=docs, images=[])
            return docs
        except Exception as docling_error:
            logger.warning(
                "Docling parsing failed for %s. Falling back to PyMuPDF. Structural metadata (h1/h2/h3) will be empty. Error: %s",
                os.path.basename(tmp_path),
                docling_error,
            )
            return DocumentLoader._load_pdf_with_pymupdf(
                tmp_path,
                return_assets=return_assets,
            )

    @staticmethod
    def load_pdf(file_data, *, return_assets: bool = False):
        try:
            with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(file_data)
                tmp_path = tmp_file.name
            try:
                return DocumentLoader.load_pdf_from_path(
                    tmp_path,
                    return_assets=return_assets,
                )
            finally:
                # Delete
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"Error loading PDF: {e}")
            raise ValueError(f"Error loading PDF: {e}")

    @staticmethod
    def load_docx(file_data):
        try:
            with NamedTemporaryFile(delete=False, suffix=".docx") as tmp_file:
                tmp_file.write(file_data)
                tmp_path = tmp_file.name
            try:
                loader = Docx2txtLoader(tmp_path)
                documents = loader.load()
                return documents
            finally:
                # Delete
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"Error loading DOCX: {e}")
            raise ValueError(f"Error loading DOCX: {e}")

    @staticmethod
    def _extract_pptx_slide_text(slide) -> str:
        texts = []
        for shape in getattr(slide, "shapes", []):
            try:
                if hasattr(shape, "text") and str(shape.text or "").strip():
                    texts.append(str(shape.text).strip())
                    continue
                table = getattr(shape, "table", None)
                if table is not None:
                    for row in table.rows:
                        row_texts = []
                        for cell in row.cells:
                            cell_text = str(getattr(cell, "text", "") or "").strip()
                            if cell_text:
                                row_texts.append(cell_text)
                        if row_texts:
                            texts.append(" | ".join(row_texts))
            except Exception:
                continue
        return DocumentLoader._post_clean_pdf_text("\n".join(texts).strip())

    @staticmethod
    def load_pptx(file_data):
        try:
            from pptx import Presentation
        except Exception as e:
            logger.error(f"python-pptx is not installed or unavailable: {e}")
            raise ValueError("Current environment is missing python-pptx; cannot parse PPTX")

        try:
            with NamedTemporaryFile(delete=False, suffix=".pptx", mode="wb") as tmp_file:
                tmp_file.write(file_data)
                tmp_path = tmp_file.name
            try:
                prs = Presentation(tmp_path)
                source_name = os.path.basename(tmp_path)
                documents = []
                for idx, slide in enumerate(prs.slides, start=1):
                    slide_text = DocumentLoader._extract_pptx_slide_text(slide)
                    if not slide_text:
                        continue
                    documents.append(
                        Document(
                            page_content=slide_text,
                            metadata={
                                "slide": idx,
                                "page": idx,
                                "file_type": "pptx",
                                "source": source_name,
                                "parser_backend": "python-pptx",
                            },
                        )
                    )
                if not documents:
                    raise ValueError("No usable text extracted from PPTX")
                logger.info("PPTX loaded with %s slides", len(documents))
                return documents
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        except Exception as e:
            logger.error(f"Error loading PPTX: {e}")
            raise ValueError(f"Error loading PPTX: {e}")

    @staticmethod
    def load_text(file_data):
        try:
            with NamedTemporaryFile(delete=False, suffix=".txt", mode="wb") as tmp_file:
                tmp_file.write(file_data)
                tmp_path = tmp_file.name
            try:
                logger.debug("Temp text file created at: %s", tmp_path)
                # 
                with open(tmp_path, "rb") as f:
                    raw_data = f.read()
                detected = chardet.detect(raw_data)
                encoding = detected.get("encoding", "utf-8")
                logger.debug("Detected text encoding: %s", encoding)
                loader = TextLoader(tmp_path, encoding=encoding)
                documents = loader.load()
                logger.debug("Loaded %s text document chunks", len(documents))
                return documents
            finally:
                # Delete
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"Error loading text: {e}")
            raise ValueError(f"Error loading text: {e}")

    @staticmethod
    def load(file_data, file_type):
        file_type = file_type.lower()
        if file_type == "pdf":
            return DocumentLoader.load_pdf(file_data)
        if file_type == "docx":
            return DocumentLoader.load_docx(file_data)
        if file_type == "pptx":
            return DocumentLoader.load_pptx(file_data)
        if file_type in ["txt", "md"]:
            return DocumentLoader.load_text(file_data)
        raise ValueError(f"Unsupported file type: {file_type}")

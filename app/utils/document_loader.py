from __future__ import annotations

import io
import os
import re
from collections import Counter
from tempfile import NamedTemporaryFile
from typing import Any

import chardet
import pdfplumber
from langchain_community.document_loaders import Docx2txtLoader, TextLoader
from langchain_core.documents import Document

from app.config import Config
from app.utils.logger import get_logger
from app.utils.vlm_client import is_valid_chart, vlm_client

logger = get_logger(__name__)


class DocumentLoader:
    @staticmethod
    def _pre_clean_pdf_text(text: str) -> str:
        normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
        normalized = normalized.replace("\u00a0", " ").replace("\u3000", " ")
        normalized = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", normalized)
        normalized = re.sub(r"[ \t]+", " ", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    @staticmethod
    def _looks_like_page_marker(line: str) -> bool:
        text = (line or "").strip()
        if not text:
            return False
        if re.fullmatch(r"(?:第\s*)?\d+\s*(?:页)?(?:\s*/\s*\d+)?", text):
            return True
        if re.fullmatch(r"(?i)page\s*\d+(?:\s*of\s*\d+)?", text):
            return True
        return False

    @staticmethod
    def _detect_repeated_margin_lines(page_texts, window: int = 2):
        if len(page_texts or []) < 2:
            return set()
        header_counts = Counter()
        footer_counts = Counter()
        for page_text in page_texts:
            lines = [line.strip() for line in (page_text or "").splitlines()]
            lines = [line for line in lines if line]
            if not lines:
                continue
            head_lines = lines[:window]
            tail_lines = lines[-window:]
            for line in set(head_lines):
                header_counts[line] += 1
            for line in set(tail_lines):
                footer_counts[line] += 1
        min_repeat = max(2, int(len(page_texts) * 0.6))
        repeated = set()
        for line, count in header_counts.items():
            if count >= min_repeat and (
                len(line) <= 80 or DocumentLoader._looks_like_page_marker(line)
            ):
                repeated.add(line)
        for line, count in footer_counts.items():
            if count >= min_repeat and (
                len(line) <= 80 or DocumentLoader._looks_like_page_marker(line)
            ):
                repeated.add(line)
        return repeated

    @staticmethod
    def _remove_margin_lines(text: str, noisy_lines):
        if not noisy_lines:
            return text or ""
        kept_lines = []
        for line in (text or "").splitlines():
            if line.strip() in noisy_lines:
                continue
            kept_lines.append(line)
        return "\n".join(kept_lines)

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
            [f"图片描述: {desc.strip()}" for desc in image_descs if desc.strip()]
        )
        return (text + appendix).strip()

    @staticmethod
    def _load_pdf_with_docling(tmp_path: str):
        from docling.document_converter import DocumentConverter

        try:
            from docling_core.transforms.chunker import HierarchicalChunker
        except Exception:
            from docling.chunking import HierarchicalChunker

        converter = DocumentConverter()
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
                if not is_valid_chart(image):
                    continue
                desc = vlm_client.safe_describe_image(image, max_retries=2)
                if desc:
                    image_descs.append(desc)

            page_content = DocumentLoader._compose_docling_text(base_text, image_descs)
            if not page_content:
                continue

            metadata = {
                "file_type": "pdf",
                "source": source_name,
                "h1": h1,
                "h2": h2,
                "h3": h3,
                "docling_hierarchical": True,
                "parser_backend": "docling",
                "image_desc_count": len(image_descs),
            }
            if page_no is not None:
                metadata["page"] = page_no

            documents.append(Document(page_content=page_content, metadata=metadata))

        if not documents:
            raise ValueError("Docling 未产出可用文本分块")
        logger.info("Docling loaded %s chunks", len(documents))
        return documents

    @staticmethod
    def _load_pdf_with_pdfplumber(tmp_path: str):
        page_texts = []
        # pdfplumber解析PDF文档对中文支持较好
        with pdfplumber.open(tmp_path) as pdf:
            for page in pdf.pages:
                raw_text = page.extract_text() or ""
                page_texts.append(DocumentLoader._pre_clean_pdf_text(raw_text))

        noisy_lines = DocumentLoader._detect_repeated_margin_lines(page_texts)
        documents = []
        source_name = os.path.basename(tmp_path)
        for i, page_text in enumerate(page_texts):
            no_margin_text = DocumentLoader._remove_margin_lines(page_text, noisy_lines)
            cleaned_text = DocumentLoader._post_clean_pdf_text(no_margin_text)
            if not cleaned_text:
                continue
            documents.append(
                Document(
                    page_content=cleaned_text,
                    metadata={
                        "page": i + 1,
                        "file_type": "pdf",
                        "source": source_name,
                        "parser_backend": "pdfplumber",
                    },
                )
            )
        return documents

    @staticmethod
    def load_pdf(file_data):
        try:
            with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(file_data)
                tmp_path = tmp_file.name
            try:
                backend = str(Config.DOC_PARSER_BACKEND or "docling").strip().lower()
                fallback = str(Config.DOC_PARSER_FALLBACK or "pdfplumber").strip().lower()
                if backend == "docling":
                    try:
                        return DocumentLoader._load_pdf_with_docling(tmp_path)
                    except Exception as docling_error:
                        logger.warning("Docling 解析失败，回退到 %s: %s", fallback, docling_error)
                        if fallback != "pdfplumber":
                            raise
                return DocumentLoader._load_pdf_with_pdfplumber(tmp_path)
            finally:
                # 最后手动删除临时文件
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"加载PDF时出错:{e}")
            raise ValueError(f"加载PDF时出错:{e}")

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
                # 最后手动删除临时文件
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"加载docx时出错:{e}")
            raise ValueError(f"加载docx时出错:{e}")

    @staticmethod
    def load_text(file_data):
        try:
            with NamedTemporaryFile(delete=False, suffix=".txt", mode="wb") as tmp_file:
                tmp_file.write(file_data)
                tmp_path = tmp_file.name
            try:
                logger.debug("Temp text file created at: %s", tmp_path)
                # 检测文件编码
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
                # 最后手动删除临时文件
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"加载text时出错:{e}")
            raise ValueError(f"加载text时出错:{e}")

    @staticmethod
    def load(file_data, file_type):
        file_type = file_type.lower()
        if file_type == "pdf":
            return DocumentLoader.load_pdf(file_data)
        if file_type == "docx":
            return DocumentLoader.load_docx(file_data)
        if file_type in ["txt", "md"]:
            return DocumentLoader.load_text(file_data)
        raise ValueError(f"不支持的文件类型:{file_type}")

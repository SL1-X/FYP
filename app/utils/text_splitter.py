from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextSplitter:
    """Unified splitter for blind / structure chunking.

    Backward compatibility:
    - legacy callers can keep passing auto_tune/chunk_size/chunk_overlap only.
    - when strategy is omitted, default is "structure".
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        auto_tune: bool = True,
        strategy: str | None = None,
    ):
        self.auto_tune = bool(auto_tune)
        self.strategy = str(strategy or "structure").strip().lower()
        if self.strategy not in {"blind", "structure"}:
            raise ValueError("strategy must be one of: blind/structure")

        self.manual_chunk_size = (
            int(chunk_size) if chunk_size is not None and int(chunk_size) > 0 else None
        )
        self.manual_chunk_overlap = (
            int(chunk_overlap)
            if chunk_overlap is not None and int(chunk_overlap) >= 0
            else None
        )
        self.default_chunk_size = 620
        self.default_chunk_overlap = 80
        self.separators = ["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""]

    def _is_heading_line(self, line: str) -> bool:
        txt = (line or "").strip()
        if not txt or len(txt) > 80:
            return False
        if txt.startswith("#"):
            return True
        if re.match(r"^第[一二三四五六七八九十百0-9]+[章节部分条款]\s*", txt):
            return True
        if re.match(r"^[0-9]+(\.[0-9]+){0,3}\s+", txt):
            return True
        if re.match(r"^[（(]?[一二三四五六七八九十0-9]+[)）、.]\s*", txt):
            return True
        if txt.endswith(":") or txt.endswith("："):
            return True
        return False

    def _segment_text_by_headings(self, text: str):
        lines = (text or "").splitlines()
        sections = []
        current_title = "未命名章节"
        current_lines = []
        for raw in lines:
            line = raw.rstrip()
            if self._is_heading_line(line):
                if current_lines:
                    body = "\n".join(current_lines).strip()
                    if body:
                        sections.append((current_title, body))
                current_title = line.strip()[:80]
                current_lines = []
            else:
                current_lines.append(line)
        if current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
        if not sections and (text or "").strip():
            sections = [("未命名章节", text.strip())]
        return sections

    def _dynamic_child_size(self, text: str, base_chunk_size: int) -> int:
        length = len((text or "").strip())
        if length < 1200:
            return max(260, min(base_chunk_size, 520))
        if length > 12000:
            return max(base_chunk_size, 900)
        return base_chunk_size

    def _file_type_bucket(self, file_type: str | None) -> str:
        normalized = str(file_type or "").strip().lower().lstrip(".")
        if normalized == "pdf":
            return "pdf"
        if normalized == "docx":
            return "docx"
        if normalized == "md":
            return "markdown"
        if normalized == "txt":
            return "txt"
        return "generic"

    def _auto_base_params(
        self,
        *,
        text_length: int,
        heading_count: int,
        file_type: str | None,
    ) -> tuple[int, int]:
        bucket = self._file_type_bucket(file_type)
        base_map = {
            "pdf": (700, 90),
            "docx": (640, 80),
            "markdown": (520, 70),
            "txt": (560, 70),
            "generic": (620, 80),
        }
        chunk_size, chunk_overlap = base_map.get(
            bucket, (self.default_chunk_size, self.default_chunk_overlap)
        )

        if text_length < 3000:
            chunk_size -= 100
            chunk_overlap -= 15
        elif text_length > 40000:
            chunk_size += 180
            chunk_overlap += 30
        elif text_length > 18000:
            chunk_size += 120
            chunk_overlap += 20

        if heading_count >= 6:
            chunk_size -= 40
            chunk_overlap -= 5

        chunk_size = max(320, min(chunk_size, 1100))
        chunk_overlap = max(20, min(chunk_overlap, min(220, chunk_size // 3)))
        return chunk_size, chunk_overlap

    def _resolve_chunk_params(
        self,
        *,
        source_text: str,
        sections: list[tuple[str, str]],
        file_type: str | None,
    ) -> dict[str, int]:
        if not self.auto_tune:
            base_chunk_size = max(200, int(self.manual_chunk_size or 512))
            base_chunk_overlap = max(0, int(self.manual_chunk_overlap or 50))
        else:
            heading_count = max(len(sections) - 1, 0)
            base_chunk_size, base_chunk_overlap = self._auto_base_params(
                text_length=len(source_text),
                heading_count=heading_count,
                file_type=file_type,
            )

        child_chunk_size = self._dynamic_child_size(source_text, base_chunk_size)
        parent_chunk_size = max(700, min(int(child_chunk_size * 2.2), 2200))
        parent_chunk_overlap = max(60, min(int(base_chunk_overlap * 1.5), 280))
        return {
            "child_chunk_size": child_chunk_size,
            "child_chunk_overlap": base_chunk_overlap,
            "parent_chunk_size": parent_chunk_size,
            "parent_chunk_overlap": parent_chunk_overlap,
        }

    def _split_children(
        self,
        text: str,
        *,
        child_size: int,
        child_overlap: int,
    ) -> list[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_size,
            chunk_overlap=child_overlap,
            length_function=len,
            separators=self.separators,
        )
        docs = splitter.create_documents([text])
        return [(doc.page_content or "").strip() for doc in docs if (doc.page_content or "").strip()]

    def split_documents(self, documents, doc_id, file_type: str | None = None):
        if not documents:
            return []
        results = []
        child_idx = 0
        parent_idx = 0
        for source_doc_idx, source_doc in enumerate(documents):
            source_text = (source_doc.page_content or "").strip()
            if not source_text:
                continue
            base_meta = dict(source_doc.metadata or {})
            detected_file_type = base_meta.get("file_type") or file_type
            is_docling_hierarchical = bool(base_meta.get("docling_hierarchical"))

            sections = (
                [
                    (
                        " / ".join(
                            [
                                str(base_meta.get("h1") or "").strip(),
                                str(base_meta.get("h2") or "").strip(),
                                str(base_meta.get("h3") or "").strip(),
                            ]
                        ).strip(" /")
                        or "未命名章节",
                        source_text,
                    )
                ]
                if is_docling_hierarchical
                else (
                    self._segment_text_by_headings(source_text)
                    if self.strategy != "blind"
                    else [("未命名章节", source_text)]
                )
            )
            chunk_params = self._resolve_chunk_params(
                source_text=source_text,
                sections=sections,
                file_type=detected_file_type,
            )
            child_size = chunk_params["child_chunk_size"]
            child_overlap = chunk_params["child_chunk_overlap"]
            parent_size = chunk_params["parent_chunk_size"]
            parent_overlap = chunk_params["parent_chunk_overlap"]

            parent_splitter = RecursiveCharacterTextSplitter(
                chunk_size=parent_size,
                chunk_overlap=parent_overlap,
                length_function=len,
                separators=self.separators,
            )

            for section_idx, (section_title, section_text) in enumerate(sections):
                if not section_text.strip():
                    continue
                parent_docs = parent_splitter.create_documents(
                    [section_text], metadatas=[base_meta]
                )
                for section_parent_idx, parent_doc in enumerate(parent_docs):
                    parent_text = (parent_doc.page_content or "").strip()
                    if not parent_text:
                        continue
                    parent_chunk_id = f"{doc_id}_p{parent_idx}"
                    parent_idx += 1
                    results.append(
                        {
                            "id": parent_chunk_id,
                            "text": parent_text,
                            "chunk_index": parent_idx - 1,
                            "metadata": {
                                **dict(parent_doc.metadata or {}),
                                "chunk_level": "parent",
                                "parent_chunk_id": parent_chunk_id,
                                "section_title": section_title,
                                "section_index": section_idx,
                                "source_doc_index": source_doc_idx,
                                "parent_in_section_index": section_parent_idx,
                                "chunk_strategy": self.strategy,
                                "effective_child_chunk_size": child_size,
                                "effective_child_chunk_overlap": child_overlap,
                                "effective_parent_chunk_size": parent_size,
                                "effective_parent_chunk_overlap": parent_overlap,
                                "source_file_type": str(detected_file_type or ""),
                            },
                        }
                    )

                    child_texts = self._split_children(
                        parent_text,
                        child_size=child_size,
                        child_overlap=child_overlap,
                    )
                    for child_in_parent_idx, child_text in enumerate(child_texts):
                        if not child_text:
                            continue
                        child_chunk_id = f"{doc_id}_c{child_idx}"
                        child_idx += 1
                        results.append(
                            {
                                "id": child_chunk_id,
                                "text": child_text,
                                "chunk_index": child_idx - 1,
                                "metadata": {
                                    **dict(parent_doc.metadata or {}),
                                    "chunk_level": "child",
                                    "parent_chunk_id": parent_chunk_id,
                                    "section_title": section_title,
                                    "section_index": section_idx,
                                    "source_doc_index": source_doc_idx,
                                    "child_in_parent_index": child_in_parent_idx,
                                    "chunk_strategy": self.strategy,
                                    "effective_child_chunk_size": child_size,
                                    "effective_child_chunk_overlap": child_overlap,
                                    "effective_parent_chunk_size": parent_size,
                                    "effective_parent_chunk_overlap": parent_overlap,
                                    "source_file_type": str(detected_file_type or ""),
                                },
                            },
                        )
        return results

from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextSplitter:
    """Unified splitter with sentence-aware child chunking and parent-child dedup."""

    SENTENCE_ENDINGS = {".", "!", "?", "。", "！", "？"}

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
        self.separators = ["\n\n", "\n", ".", "!", "?", ",", " ", ""]

        self.default_child_min_tokens = 100
        self.default_child_max_tokens = 200
        self.default_parent_min_tokens = 500
        self.default_parent_max_tokens = 1000
        self.short_parent_cutoff_tokens = 300
        self.max_child_sentences = 3

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip()

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        txt = str(text or "")
        # Prefer language-agnostic approximation: English words + CJK chars.
        en_words = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", txt)
        cjk_chars = re.findall(r"[\u4e00-\u9fff]", txt)
        total = len(en_words) + len(cjk_chars)
        if total > 0:
            return total
        # Fallback for symbol-heavy text.
        stripped = txt.strip()
        return max(1, len(stripped) // 4) if stripped else 0

    def _is_heading_line(self, line: str) -> bool:
        txt = (line or "").strip()
        if not txt or len(txt) > 120:
            return False
        if txt.startswith("#"):
            return True
        if re.match(r"^[0-9]+(\.[0-9]+){0,3}\s+", txt):
            return True
        if re.match(r"^\(?[0-9]+[\)\.\-:]\s*", txt):
            return True
        if txt.endswith(":") or txt.endswith("："):
            return True
        return False

    def _segment_text_by_headings(self, text: str) -> list[tuple[str, str]]:
        lines = (text or "").splitlines()
        sections: list[tuple[str, str]] = []
        current_title = ""
        current_lines: list[str] = []
        for raw in lines:
            line = raw.rstrip()
            if self._is_heading_line(line):
                if current_lines:
                    body = "\n".join(current_lines).strip()
                    if body:
                        sections.append((current_title, body))
                current_title = line.strip()[:120]
                current_lines = []
            else:
                current_lines.append(line)
        if current_lines:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
        if not sections and (text or "").strip():
            sections = [("", text.strip())]
        return sections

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

        # Convert legacy char-based settings to token-ish thresholds.
        child_max_tokens = max(80, min(420, int(base_chunk_size / 4)))
        child_min_tokens = max(50, min(child_max_tokens, int(child_max_tokens * 0.5)))
        if self.auto_tune:
            child_min_tokens = self.default_child_min_tokens
            child_max_tokens = self.default_child_max_tokens

        parent_min_tokens = self.default_parent_min_tokens
        parent_max_tokens = self.default_parent_max_tokens
        if not self.auto_tune:
            parent_max_tokens = max(420, min(2000, int((base_chunk_size * 2.2) / 4)))
            parent_min_tokens = max(250, min(parent_max_tokens, int(parent_max_tokens * 0.55)))

        return {
            "child_chunk_overlap": base_chunk_overlap,
            "child_min_tokens": child_min_tokens,
            "child_max_tokens": child_max_tokens,
            "parent_min_tokens": parent_min_tokens,
            "parent_max_tokens": parent_max_tokens,
            "short_parent_cutoff_tokens": self.short_parent_cutoff_tokens,
        }

    def _split_paragraphs(self, text: str) -> list[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", str(text or "")) if p.strip()]
        if paragraphs:
            return paragraphs
        single = self._normalize_whitespace(text)
        return [single] if single else []

    def _split_sentences(self, text: str) -> list[str]:
        cleaned = str(text or "").strip()
        if not cleaned:
            return []
        sentences: list[str] = []
        current: list[str] = []
        for ch in cleaned:
            current.append(ch)
            if ch in self.SENTENCE_ENDINGS:
                sentence = "".join(current).strip()
                if sentence:
                    sentences.append(sentence)
                current = []
        tail = "".join(current).strip()
        if tail:
            sentences.append(tail)
        return sentences

    def _force_cut_text(self, text: str, max_tokens: int) -> list[str]:
        cleaned = str(text or "").strip()
        if not cleaned:
            return []
        if max_tokens <= 1:
            return [cleaned]
        hard_chunk_chars = max(40, max_tokens * 4)
        return [
            cleaned[idx : idx + hard_chunk_chars].strip()
            for idx in range(0, len(cleaned), hard_chunk_chars)
            if cleaned[idx : idx + hard_chunk_chars].strip()
        ]

    def _split_long_sentence_by_words(self, sentence: str, max_tokens: int) -> list[str]:
        sentence = str(sentence or "").strip()
        if not sentence:
            return []
        if self._estimate_tokens(sentence) <= max_tokens:
            return [sentence]
        words = re.findall(r"\S+\s*", sentence)
        if not words:
            return self._force_cut_text(sentence, max_tokens)
        pieces: list[str] = []
        current = ""
        for token in words:
            token = token
            candidate = f"{current}{token}"
            if current and self._estimate_tokens(candidate) > max_tokens:
                pieces.append(current.strip())
                current = token
            else:
                current = candidate
        if current.strip():
            pieces.append(current.strip())
        normalized = [p for p in pieces if p]
        # Last fallback: single token still too large and has no split point.
        output: list[str] = []
        for piece in normalized:
            if self._estimate_tokens(piece) <= max_tokens:
                output.append(piece)
            else:
                output.extend(self._force_cut_text(piece, max_tokens))
        return output

    def _build_parent_chunks(
        self,
        section_text: str,
        *,
        min_tokens: int,
        max_tokens: int,
    ) -> list[str]:
        paragraphs = self._split_paragraphs(section_text)
        if not paragraphs:
            return []
        chunks: list[str] = []
        current_parts: list[str] = []
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            para_tokens = self._estimate_tokens(para)
            if not current_parts:
                current_parts = [para]
                continue
            candidate = "\n\n".join(current_parts + [para])
            candidate_tokens = self._estimate_tokens(candidate)
            current_tokens = self._estimate_tokens("\n\n".join(current_parts))
            if candidate_tokens > max_tokens and current_tokens >= min_tokens:
                chunks.append("\n\n".join(current_parts).strip())
                current_parts = [para]
                continue
            current_parts.append(para)
            if para_tokens > max_tokens and len(current_parts) == 1:
                chunks.append(para)
                current_parts = []
        if current_parts:
            chunks.append("\n\n".join(current_parts).strip())
        return [c for c in chunks if c]

    def _build_child_chunks(
        self,
        parent_text: str,
        *,
        min_tokens: int,
        max_tokens: int,
        max_sentences: int,
    ) -> list[str]:
        paragraphs = self._split_paragraphs(parent_text)
        units: list[str] = []
        for paragraph in paragraphs:
            for sentence in self._split_sentences(paragraph):
                if self._estimate_tokens(sentence) > max_tokens:
                    units.extend(self._split_long_sentence_by_words(sentence, max_tokens))
                else:
                    units.append(sentence.strip())
        if not units:
            normalized = self._normalize_whitespace(parent_text)
            return [normalized] if normalized else []

        chunks: list[str] = []
        current_units: list[str] = []
        for unit in units:
            unit = unit.strip()
            if not unit:
                continue
            if not current_units:
                current_units = [unit]
                continue
            candidate_units = current_units + [unit]
            candidate_text = " ".join(candidate_units).strip()
            candidate_tokens = self._estimate_tokens(candidate_text)
            current_text = " ".join(current_units).strip()
            current_tokens = self._estimate_tokens(current_text)
            if (
                len(current_units) >= max_sentences
                or (candidate_tokens > max_tokens and current_tokens >= min_tokens)
            ):
                chunks.append(current_text)
                current_units = [unit]
            elif candidate_tokens > max_tokens:
                chunks.append(current_text)
                current_units = [unit]
            else:
                current_units = candidate_units
        if current_units:
            chunks.append(" ".join(current_units).strip())
        return [c for c in chunks if c]

    def _fallback_split_children(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap: int,
    ) -> list[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max(120, max_tokens * 4),
            chunk_overlap=max(0, int(overlap)),
            length_function=len,
            separators=self.separators,
        )
        docs = splitter.create_documents([text])
        return [
            (doc.page_content or "").strip()
            for doc in docs
            if (doc.page_content or "").strip()
        ]

    def split_documents(self, documents, doc_id, file_type: str | None = None):
        if not documents:
            return []
        results = []
        parent_idx = 0
        child_idx = 0
        standard_idx = 0

        for source_doc_idx, source_doc in enumerate(documents):
            source_text = (source_doc.page_content or "").strip()
            if not source_text:
                continue
            base_meta = dict(source_doc.metadata or {})
            detected_file_type = base_meta.get("file_type") or file_type
            is_docling_hierarchical = bool(base_meta.get("docling_hierarchical"))

            section_title_from_meta = " / ".join(
                [
                    str(base_meta.get("h1") or "").strip(),
                    str(base_meta.get("h2") or "").strip(),
                    str(base_meta.get("h3") or "").strip(),
                ]
            ).strip(" /")
            sections = (
                [(section_title_from_meta or "", source_text)]
                if is_docling_hierarchical
                else (
                    self._segment_text_by_headings(source_text)
                    if self.strategy != "blind"
                    else [("", source_text)]
                )
            )
            params = self._resolve_chunk_params(
                source_text=source_text,
                sections=sections,
                file_type=detected_file_type,
            )
            child_min_tokens = params["child_min_tokens"]
            child_max_tokens = params["child_max_tokens"]
            parent_min_tokens = params["parent_min_tokens"]
            parent_max_tokens = params["parent_max_tokens"]
            short_parent_cutoff = params["short_parent_cutoff_tokens"]

            for section_idx, (section_title, section_text) in enumerate(sections):
                if not section_text.strip():
                    continue
                parent_texts = self._build_parent_chunks(
                    section_text,
                    min_tokens=parent_min_tokens,
                    max_tokens=parent_max_tokens,
                )
                if not parent_texts:
                    parent_texts = [section_text.strip()]

                for section_parent_idx, parent_text in enumerate(parent_texts):
                    parent_text = parent_text.strip()
                    if not parent_text:
                        continue
                    normalized_parent = self._normalize_whitespace(parent_text)
                    parent_tokens = self._estimate_tokens(parent_text)
                    parent_chunk_id = f"{doc_id}_p{parent_idx}"
                    parent_idx += 1

                    children = self._build_child_chunks(
                        parent_text,
                        min_tokens=child_min_tokens,
                        max_tokens=child_max_tokens,
                        max_sentences=self.max_child_sentences,
                    )
                    if not children:
                        children = self._fallback_split_children(
                            parent_text,
                            max_tokens=child_max_tokens,
                            overlap=params["child_chunk_overlap"],
                        )

                    filtered_children: list[str] = []
                    for child in children:
                        normalized_child = self._normalize_whitespace(child)
                        if not normalized_child:
                            continue
                        if normalized_child == normalized_parent:
                            continue
                        if normalized_child not in normalized_parent:
                            continue
                        filtered_children.append(child.strip())

                    should_degrade_to_standard = (
                        parent_tokens < short_parent_cutoff or len(filtered_children) <= 1
                    )
                    if should_degrade_to_standard:
                        standard_chunk_id = f"{doc_id}_s{standard_idx}"
                        standard_idx += 1
                        results.append(
                            {
                                "id": standard_chunk_id,
                                "text": parent_text,
                                "chunk_index": standard_idx - 1,
                                "metadata": {
                                    **dict(base_meta or {}),
                                    "chunk_level": "standard",
                                    "parent_chunk_id": None,
                                    "section_title": section_title,
                                    "section_index": section_idx,
                                    "source_doc_index": source_doc_idx,
                                    "parent_in_section_index": section_parent_idx,
                                    "chunk_strategy": self.strategy,
                                    "effective_child_chunk_size": child_max_tokens,
                                    "effective_child_chunk_overlap": params["child_chunk_overlap"],
                                    "effective_parent_chunk_size": parent_max_tokens,
                                    "effective_parent_chunk_overlap": 0,
                                    "source_file_type": str(detected_file_type or ""),
                                },
                            }
                        )
                        continue

                    results.append(
                        {
                            "id": parent_chunk_id,
                            "text": parent_text,
                            "chunk_index": parent_idx - 1,
                            "metadata": {
                                **dict(base_meta or {}),
                                "chunk_level": "parent",
                                "parent_chunk_id": parent_chunk_id,
                                "section_title": section_title,
                                "section_index": section_idx,
                                "source_doc_index": source_doc_idx,
                                "parent_in_section_index": section_parent_idx,
                                "chunk_strategy": self.strategy,
                                "effective_child_chunk_size": child_max_tokens,
                                "effective_child_chunk_overlap": params["child_chunk_overlap"],
                                "effective_parent_chunk_size": parent_max_tokens,
                                "effective_parent_chunk_overlap": 0,
                                "source_file_type": str(detected_file_type or ""),
                            },
                        }
                    )

                    for child_in_parent_idx, child_text in enumerate(filtered_children):
                        child_chunk_id = f"{doc_id}_c{child_idx}"
                        child_idx += 1
                        results.append(
                            {
                                "id": child_chunk_id,
                                "text": child_text,
                                "chunk_index": child_idx - 1,
                                "metadata": {
                                    **dict(base_meta or {}),
                                    "chunk_level": "child",
                                    "parent_chunk_id": parent_chunk_id,
                                    "section_title": section_title,
                                    "section_index": section_idx,
                                    "source_doc_index": source_doc_idx,
                                    "child_in_parent_index": child_in_parent_idx,
                                    "chunk_strategy": self.strategy,
                                    "effective_child_chunk_size": child_max_tokens,
                                    "effective_child_chunk_overlap": params["child_chunk_overlap"],
                                    "effective_parent_chunk_size": parent_max_tokens,
                                    "effective_parent_chunk_overlap": 0,
                                    "source_file_type": str(detected_file_type or ""),
                                },
                            },
                        )
        return results

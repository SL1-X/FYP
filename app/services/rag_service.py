from app.utils.logger import get_logger
from app.services.settings_service import (
    settings_service,
    DEFAULT_RAG_SYSTEM_PROMPT,
    DEFAULT_RAG_QUERY_PROMPT,
    DEFAULT_ANSWER_LAYOUT_PROMPT,
    build_language_policy_prompt,
)
from app.services.retrieval_service import retrieval_service
from app.services.query_rewrite_service import query_rewrite_service
from app.services.answer_evaluator_service import answer_evaluator_service
from app.utils.llm_factory import LLMFactory
from app.config import Config
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Dict, Any, Optional
import json
import re
import time

logger = get_logger(__name__)


class RAGService:
    def __init__(self):
        self.settings = settings_service.get()
        logger.debug("RAG settings loaded: %s", self.settings)
        self.rag_prompt = self._build_rag_prompt(self.settings)

    def _build_rag_prompt(self, settings: dict):
        rag_system_prompt = settings.get("rag_system_prompt") or DEFAULT_RAG_SYSTEM_PROMPT
        rag_query_prompt = settings.get("rag_query_prompt") or DEFAULT_RAG_QUERY_PROMPT
        language_policy_prompt = build_language_policy_prompt(
            settings.get("language", "en")
        )
        return ChatPromptTemplate.from_messages(
            [
                ("system", rag_system_prompt),
                ("system", DEFAULT_ANSWER_LAYOUT_PROMPT),
                (
                    "system",
                    "Dynamic answer format recommendation for this turn:\n{format_hint}\n"
                    "Use this as guidance, and adapt when evidence quality or question complexity requires.",
                ),
                ("system", language_policy_prompt),
                ("human", rag_query_prompt),
            ]
        )

    def _retrieve_documents(self, kb_id, question, retrieval_mode="hybrid", top_k=15, vector_threshold=0.05, vector_weight=0.3, keyword_threshold=0.5):
        # Knowledge baseName
        collection_name = f"kb_{kb_id}"
        
        # Using Retrieval Mode,Using 
        if retrieval_mode is None:
            retrieval_mode = self.settings.get("retrieval_mode", "hybrid")
            
        if retrieval_mode == "vector":
            docs = retrieval_service.vector_search(
                collection_name=collection_name, 
                query=question, 
                top_k=top_k,
                score_threshold=vector_threshold,
                rerank=True
            )
        elif retrieval_mode == "keyword":
            docs = retrieval_service.keyword_search(
                collection_name=collection_name, 
                query=question, 
                top_k=top_k,
                score_threshold=keyword_threshold,
                rerank=True
            )
        elif retrieval_mode == "hybrid":
            docs = retrieval_service.hybrid_search(
                collection_name=collection_name, 
                query=question,
                top_k=top_k,
                vector_weight=vector_weight,
                vector_threshold=vector_threshold,
                keyword_threshold=keyword_threshold
            )
        elif retrieval_mode == "agentic":
            # agentic Using Hybrid Retrieval, ask_stream 
            docs = retrieval_service.hybrid_search(
                collection_name=collection_name,
                query=question,
                top_k=top_k,
                vector_weight=vector_weight,
                vector_threshold=vector_threshold,
                keyword_threshold=keyword_threshold
            )
        else:
            logger.warning(f"Unknown retrieval mode: {retrieval_mode}, fallback to vector retrieval")
            docs = retrieval_service.vector_search(
                collection_name=collection_name, 
                query=question,
                top_k=top_k,
                score_threshold=vector_threshold
            )
        logger.info("Retrieved %s documents with mode=%s", len(docs), retrieval_mode)
        return docs

    def _build_history_text(self, history):
        if not history:
            return "None"
        lines = []
        for msg in history[-20:]:
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            speaker = "Assistant" if role == "assistant" else "User"
            lines.append(f"{speaker}: {content}")
        return "\n".join(lines) if lines else "None"

    def _detect_question_style(self, question: str) -> tuple[str, str]:
        q = (question or "").strip().lower()
        if not q:
            return ("list", "The question is broad, so a structured key-point format is the safest default.")

        compare_patterns = ["compare", "difference", "vs", "versus", "tradeoff"]
        step_patterns = ["how to", "step", "setup", "install", "configure", "debug", "fix", "procedure"]
        list_patterns = ["list", "what are", "which", "key points", "summary", "overview"]
        decision_patterns = ["recommend", "should i", "which one", "risk", "impact"]
        timeline_patterns = ["timeline", "history", "evolution", "stages", "sequence"]

        if any(p in q for p in compare_patterns):
            return ("comparison", "The question asks for comparison, so a comparison format fits best.")
        if any(p in q for p in step_patterns):
            return ("steps", "The question is procedural, so a step-by-step format is appropriate.")
        if any(p in q for p in timeline_patterns):
            return ("timeline", "The question is time-oriented, so a timeline structure is appropriate.")
        if any(p in q for p in list_patterns):
            return ("list", "The question asks for enumeration, so numbered key points are appropriate.")
        if any(p in q for p in decision_patterns):
            return ("decision", "The question needs a recommendation, so a conclusion-plus-evidence format fits best.")

        short_question = len(q) <= 22
        yes_no_like = q.endswith("?")
        if short_question and yes_no_like:
            return ("concise", "The question is short and likely needs a direct answer first.")
        return ("list", "Use a summary plus key points by default for readability and completeness.")

    def _build_dynamic_format_hint(self, question: str, docs: List[Any], confidence: Optional[float] = None) -> str:
        style, reason = self._detect_question_style(question)
        source_count = len(docs or [])
        doc_names = set()
        for d in docs or []:
            name = (d.metadata or {}).get("doc_name")
            if name:
                doc_names.add(str(name))
        doc_count = len(doc_names)
        confidence_text = "N/A" if confidence is None else f"{round(float(confidence), 2)}"

        template_map = {
            "concise": "Template A - concise answer: 1 sentence conclusion + 2-3 key points + brief caveat if needed.",
            "list": "Template B - structured list: summary answer + numbered key points + short supporting note.",
            "steps": "Template C - step guide: goal + prerequisites + steps + validation checks.",
            "comparison": "Template D - comparison: conclusion first + markdown table + recommendation.",
            "decision": "Template E - decision support: recommendation + evidence bullets + risks/boundaries.",
            "timeline": "Template F - timeline: summary + stages or sequence + current conclusion.",
        }
        recommended = template_map.get(style, template_map["list"])
        evidence_note = (
            "If evidence is conflicting or insufficient, switch to a risk/uncertainty format: "
            "known facts, unknowns, and a conservative recommendation."
        )

        return (
            f"Recommended format: {style}\n"
            f"Reason: {reason}\n"
            f"Evidence overview: {source_count} source blocks across {doc_count} documents; current confidence {confidence_text}\n"
            f"Suggested template: {recommended}\n"
            f"Adaptive rule: {evidence_note}\n"
            "Global constraints: cite key facts with [Source N]; give the direct answer first; avoid dense paragraphs."
        )

    def _doc_dedup_key(self, doc):
        chunk_id = doc.metadata.get("chunk_id")
        doc_id = doc.metadata.get("doc_id")
        if chunk_id or doc_id:
            return (chunk_id, doc_id)
        return (None, None, doc.page_content)

    def _doc_base_score(self, doc):
        # Using ,Using Hybrid Retrieval
        rerank_score = float(doc.metadata.get("rerank_score", 0.0) or 0.0)
        if rerank_score > 0:
            return rerank_score
        rrf_score = float(doc.metadata.get("rrf_score", 0.0) or 0.0)
        if rrf_score > 0:
            return rrf_score
        vector_score = float(doc.metadata.get("vector_score", 0.0) or 0.0)
        keyword_score = float(doc.metadata.get("keyword_score", 0.0) or 0.0)
        return max(vector_score, keyword_score)

    def _fuse_subquery_results(self, subquery_results: List[Tuple[str, list]], top_k: int):
        fused: Dict[tuple, dict] = {}
        rrf_k = 60.0
        for _, docs in subquery_results:
            for rank, doc in enumerate(docs, start=1):
                key = self._doc_dedup_key(doc)
                rank_score = 1.0 / (rrf_k + rank)
                base_score = self._doc_base_score(doc)
                fusion_score = rank_score + base_score
                if key not in fused:
                    fused[key] = {"doc": doc, "score": 0.0}
                fused[key]["score"] += fusion_score
        ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
        final_docs = [item["doc"] for item in ranked[:top_k]]
        for item in ranked[:top_k]:
            item["doc"].metadata["subquery_fusion_score"] = round(item["score"], 6)
        return final_docs

    def _estimate_tokens(self, text: str) -> int:
        txt = str(text or "")
        en_words = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", txt)
        cjk_chars = re.findall(r"[\u4e00-\u9fff]", txt)
        total = len(en_words) + len(cjk_chars)
        if total > 0:
            return total
        stripped = txt.strip()
        return max(1, len(stripped) // 4) if stripped else 0

    def _merge_adjacent_chunks_for_context(
        self,
        docs: List[Document],
        *,
        max_tokens: Optional[int] = None,
        max_gap: Optional[int] = None,
    ) -> tuple[List[Document], dict]:
        ordered_docs = list(docs or [])
        if not ordered_docs:
            return [], {
                "merged_context_blocks": 0,
                "merged_chunk_count": 0,
                "avg_merged_span": 0.0,
            }

        settings_max_tokens = int(self.settings.get("context_merge_max_tokens", 700) or 700)
        cap_tokens = int(max_tokens if max_tokens is not None else settings_max_tokens)
        cap_tokens = max(180, min(cap_tokens, 1200))
        settings_max_gap = int(self.settings.get("context_merge_max_gap", 1) or 1)
        allowed_gap = int(max_gap if max_gap is not None else settings_max_gap)
        allowed_gap = max(0, min(allowed_gap, 4))
        allowed_index_diff = allowed_gap + 1

        grouped: Dict[str, List[tuple[int, int, Document]]] = {}
        for rank, doc in enumerate(ordered_docs):
            metadata = doc.metadata or {}
            doc_id = str(metadata.get("doc_id") or "").strip()
            chunk_index_raw = metadata.get("chunk_index")
            if not doc_id or chunk_index_raw is None:
                continue
            try:
                chunk_index = int(chunk_index_raw)
            except Exception:
                continue
            grouped.setdefault(doc_id, []).append((chunk_index, rank, doc))

        consumed_ranks: set[int] = set()
        merged_by_anchor: Dict[int, tuple[int, Document]] = {}

        for doc_id, items in grouped.items():
            if len(items) <= 1:
                continue
            items.sort(key=lambda x: x[0])
            idx = 0
            while idx < len(items):
                block = [items[idx]]
                next_idx = idx + 1
                while next_idx < len(items):
                    prev_chunk_index = block[-1][0]
                    curr_chunk_index = items[next_idx][0]
                    if curr_chunk_index - prev_chunk_index <= allowed_index_diff:
                        block.append(items[next_idx])
                        next_idx += 1
                        continue
                    break

                if len(block) <= 1:
                    idx = next_idx
                    continue

                merged_block: List[tuple[int, int, Document]] = []
                current_tokens = 0
                for item in block:
                    content = (item[2].page_content or "").strip()
                    item_tokens = self._estimate_tokens(content)
                    if merged_block and (current_tokens + item_tokens) > cap_tokens:
                        if len(merged_block) > 1:
                            first_rank = min(x[1] for x in merged_block)
                            merged_doc = self._build_merged_context_doc(doc_id, merged_block)
                            merged_by_anchor[first_rank] = (first_rank, merged_doc)
                            for _, rank, _ in merged_block:
                                consumed_ranks.add(rank)
                        merged_block = [item]
                        current_tokens = item_tokens
                    else:
                        merged_block.append(item)
                        current_tokens += item_tokens

                if len(merged_block) > 1:
                    first_rank = min(x[1] for x in merged_block)
                    merged_doc = self._build_merged_context_doc(doc_id, merged_block)
                    merged_by_anchor[first_rank] = (first_rank, merged_doc)
                    for _, rank, _ in merged_block:
                        consumed_ranks.add(rank)

                idx = next_idx

        merged_docs_with_rank: List[tuple[int, Document]] = []
        for rank, doc in enumerate(ordered_docs):
            if rank in merged_by_anchor:
                merged_docs_with_rank.append(merged_by_anchor[rank])
                continue
            if rank in consumed_ranks:
                continue
            merged_docs_with_rank.append((rank, doc))

        merged_docs_with_rank.sort(key=lambda x: x[0])
        merged_docs = [doc for _, doc in merged_docs_with_rank]

        spans = []
        merged_chunk_count = 0
        for doc in merged_docs:
            merged_from = (doc.metadata or {}).get("merged_from_chunk_ids") or []
            if len(merged_from) > 1:
                spans.append(len(merged_from))
                merged_chunk_count += len(merged_from)
        avg_span = round(sum(spans) / len(spans), 2) if spans else 0.0
        return merged_docs, {
            "merged_context_blocks": len(merged_docs),
            "merged_chunk_count": int(merged_chunk_count),
            "avg_merged_span": avg_span,
        }

    def _build_merged_context_doc(
        self,
        doc_id: str,
        block: List[tuple[int, int, Document]],
    ) -> Document:
        sorted_block = sorted(block, key=lambda x: x[0])
        texts = []
        chunk_ids = []
        for chunk_index, _, doc in sorted_block:
            text = (doc.page_content or "").strip()
            if text:
                texts.append(text)
            meta = doc.metadata or {}
            chunk_id = str(meta.get("chunk_id") or meta.get("id") or "").strip()
            if chunk_id:
                chunk_ids.append(chunk_id)
            elif meta.get("chunk_index") is not None:
                chunk_ids.append(f"{doc_id}_idx_{chunk_index}")
        merged_text = "\n\n".join(texts).strip()
        first_meta = dict((sorted_block[0][2].metadata or {}))
        first_chunk_index = sorted_block[0][0]
        last_chunk_index = sorted_block[-1][0]
        first_meta["chunk_level"] = "merged"
        first_meta["context_merged"] = True
        first_meta["merged_from_chunk_ids"] = chunk_ids
        first_meta["merged_from_chunk_count"] = len(chunk_ids)
        first_meta["merged_chunk_start_index"] = first_chunk_index
        first_meta["merged_chunk_end_index"] = last_chunk_index
        first_meta["merged_chunk_span"] = (last_chunk_index - first_chunk_index) + 1
        first_meta["doc_id"] = doc_id
        return Document(page_content=merged_text, metadata=first_meta)

    def _build_llm_context(self, docs: List[Any]) -> str:
        lines = []
        for i, doc in enumerate(docs or []):
            metadata = doc.metadata or {}
            doc_name = metadata.get("doc_name", "Unknown document")
            doc_id = metadata.get("doc_id", "Unknown doc_id")
            chunk_id = metadata.get("chunk_id") or metadata.get("id") or "Unknown chunk_id"
            chunk_level = metadata.get("chunk_level", "unknown")
            retrieval_type = metadata.get("retrieval_type", "unknown")
            lines.append(
                f"[Source {i+1}]\n"
                f"Document name: {doc_name}\n"
                f"doc_id: {doc_id}\n"
                f"chunk_id: {chunk_id}\n"
                f"chunk_level: {chunk_level}\n"
                f"retrieval_type: {retrieval_type}\n"
                f"Evidence content:\n{doc.page_content}"
            )
        return "\n\n".join(lines)

    def _safe_parse_json_list(self, text: str):
        if not text:
            return []
        cleaned = text.strip()
        try:
            data = json.loads(cleaned)
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
            if isinstance(data, dict):
                points = data.get("missing_points") or data.get("queries") or []
                if isinstance(points, list):
                    return [str(x).strip() for x in points if str(x).strip()]
        except Exception:
            pass
        m = re.search(r"\[[\s\S]*\]", cleaned)
        if m:
            try:
                data = json.loads(m.group(0))
                if isinstance(data, list):
                    return [str(x).strip() for x in data if str(x).strip()]
            except Exception:
                pass
        lines = []
        for line in cleaned.splitlines():
            line = line.strip().lstrip("-").strip()
            if line:
                lines.append(line)
        return lines[:5]

    def _safe_parse_json_dict(self, text: str):
        if not text:
            return {}
        content = text.strip()
        try:
            data = json.loads(content)
            return data if isinstance(data, dict) else {}
        except Exception:
            pass
        m = re.search(r"\{[\s\S]*\}", content)
        if not m:
            return {}
        try:
            data = json.loads(m.group(0))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _plan_step(
        self,
        llm,
        *,
        question: str,
        history_text: str,
        iteration: int,
        current_confidence: Optional[float],
        conf_threshold: float,
        requested_mode: str,
    ) -> dict:
        prompt = (
            "You are the strategy planner for Agentic RAG.\n"
            "Based on the question and current state, output the next execution plan.\n"
            "Output only one JSON object without explanation.\n\n"
            "JSON schema:\n"
            "1) retrieval_mode: one of vector/keyword/hybrid\n"
            "2) use_query_rewrite: true/false\n"
            "3) need_supplemental: true/false\n"
            "4) stop_if_conf_ge: number from 0 to 100\n"
            "5) reason: short English reason\n\n"
            f"Question:\n{question}\n\n"
            f"Conversation history:\n{history_text}\n\n"
            f"Current iteration: {iteration}\n"
            f"Current confidence: {current_confidence if current_confidence is not None else 'N/A'}\n"
            f"Threshold: {conf_threshold}\n"
            f"Requested mode: {requested_mode}\n"
            "Output the response strictly in English."
        )
        try:
            raw = llm.invoke(prompt)
            text = getattr(raw, "content", str(raw))
            data = self._safe_parse_json_dict(text)
        except Exception as e:
            logger.warning(f"Planner failed, using fallback strategy: {e}")
            data = {}

        planned_mode = str(data.get("retrieval_mode", "hybrid")).lower().strip()
        if planned_mode not in {"vector", "keyword", "hybrid"}:
            planned_mode = "hybrid"

        use_query_rewrite = bool(data.get("use_query_rewrite", False))
        need_supplemental = bool(data.get("need_supplemental", iteration > 1))
        stop_if_conf_ge = data.get("stop_if_conf_ge", conf_threshold)
        try:
            stop_if_conf_ge = float(stop_if_conf_ge)
        except Exception:
            stop_if_conf_ge = conf_threshold
        stop_if_conf_ge = max(0.0, min(stop_if_conf_ge, 100.0))
        reason = str(data.get("reason", "planner_fallback")).strip() or "planner_fallback"
        return {
            "iteration": int(iteration),
            "retrieval_mode": planned_mode,
            "use_query_rewrite": use_query_rewrite,
            "need_supplemental": need_supplemental,
            "stop_if_conf_ge": round(stop_if_conf_ge, 2),
            "reason": reason,
        }

    def _generate_missing_points(self, llm, question: str, answer: str, sources: list):
        source_preview = "\n\n".join(
            [f"[{idx+1}] {(s.get('content') or '')[:400]}" for idx, s in enumerate((sources or [])[:6])]
        )
        prompt = (
            "You are an answer-quality reviewer for RAG.\n"
            "Given the question, current answer, and evidence snippets, identify key missing points.\n"
            "Output only a JSON array of short English points, with no explanation.\n\n"
            f"Question:\n{question}\n\n"
            f"Current answer:\n{answer}\n\n"
            f"Evidence snippets:\n{source_preview}\n"
            "Output the response strictly in English."
        )
        raw = llm.invoke(prompt)
        text = getattr(raw, "content", str(raw))
        return self._safe_parse_json_list(text)

    def _generate_supplemental_queries(self, llm, question: str, missing_points: list):
        points_text = "\n".join([f"- {p}" for p in missing_points[:5]])
        prompt = (
            "You are a retrieval query optimizer.\n"
            "Given the user question and missing points, generate supplemental retrieval queries.\n"
            "Output only a JSON array of query strings, with no explanation.\n\n"
            f"User question:\n{question}\n\n"
            f"Missing points:\n{points_text}\n"
            "Output the response strictly in English."
        )
        raw = llm.invoke(prompt)
        text = getattr(raw, "content", str(raw))
        return self._safe_parse_json_list(text)

    def _log_observability_round(
        self,
        *,
        kb_id,
        question,
        retrieval_mode,
        subqueries,
        retrieved_chunks,
        confidence,
        iter_count,
        latency_ms,
        context_chunks=None,
        injected_parent_chunks=None,
        merged_context_blocks=None,
        merged_chunk_count=None,
        avg_merged_span=None,
    ):
        payload = {
            "subqueries": subqueries or [],
            "retrieved_chunks": int(retrieved_chunks or 0),
            "context_chunks": int(context_chunks or 0),
            "injected_parent_chunks": int(injected_parent_chunks or 0),
            "merged_context_blocks": int(merged_context_blocks or 0),
            "merged_chunk_count": int(merged_chunk_count or 0),
            "avg_merged_span": round(float(avg_merged_span or 0.0), 2),
            "confidence": round(float(confidence or 0.0), 2),
            "iter_count": int(iter_count or 1),
            "latency_ms": int(latency_ms or 0),
            "kb_id": kb_id,
            "retrieval_mode": retrieval_mode,
            "question_preview": (question or "")[:120],
        }
        logger.info(f"RAG_OBSERVABILITY {json.dumps(payload, ensure_ascii=False)}")
        return payload

    def _resolve_runtime_accuracy_policy(self, chat_style: str = "balanced") -> dict:
        normalized_style = str(chat_style or "").strip().lower()
        accuracy_profile_applied = normalized_style == "accurate"
        if not accuracy_profile_applied:
            return {
                "chat_style": normalized_style or "balanced",
                "accuracy_profile_applied": False,
                "conf_threshold_override": None,
                "max_iters_override": None,
                "min_stop_threshold": None,
                "force_supplemental_when_below_threshold": False,
            }
        return {
            "chat_style": "accurate",
            "accuracy_profile_applied": True,
            "conf_threshold_override": 88.0,
            "max_iters_override": 3,
            "min_stop_threshold": 88.0,
            "force_supplemental_when_below_threshold": True,
        }

    def _resolve_applied_thresholds(self, eval_result: dict | None) -> dict:
        profile = (eval_result or {}).get("threshold_profile") or {}
        return {
            "groundedness": float(profile.get("qualified_groundedness_threshold", 65.0)),
            "correctness": float(profile.get("qualified_correctness_threshold", 60.0)),
            "answerability": float(profile.get("qualified_answerability_threshold", 50.0)),
        }

    def ask_stream(self, kb_id, question, history=None, temperature=None, retrieval_mode=None, top_k=None, vector_threshold=None, vector_weight=None, keyword_threshold=None, chat_style="balanced"):
        self.settings = settings_service.get()
        self.rag_prompt = self._build_rag_prompt(self.settings)
        #  temperature ,Using ,Using 
        if temperature is None:
            temperature = float(self.settings.get("llm_temperature", 0.7))
        temperature = max(0.0, min(temperature, 2.0))
        
        #  LLM ,Using  temperature
        llm = LLMFactory.create_llm(self.settings, temperature=temperature)
        yield {"type": "start", "content": ""}
        chain = self.rag_prompt | llm

        # Query Rewrite:, A/B( Config.RAG_ENABLE_QUERY_REWRITE)
        rewrite_enabled = bool(getattr(Config, "RAG_ENABLE_QUERY_REWRITE", False))
        rewrite_queries = []
        if rewrite_enabled:
            rewrite_queries = query_rewrite_service.rewrite(question)

        # Using ;
        effective_top_k = int(top_k if top_k is not None else self.settings.get("top_k", 15))
        effective_vector_threshold = (
            float(vector_threshold) if vector_threshold is not None else float(self.settings.get("vector_threshold", 0.05))
        )
        effective_vector_weight = (
            float(vector_weight) if vector_weight is not None else float(self.settings.get("vector_weight", 0.3))
        )
        effective_keyword_threshold = (
            float(keyword_threshold) if keyword_threshold is not None else float(self.settings.get("keyword_threshold", 0.5))
        )
        runtime_accuracy_policy = self._resolve_runtime_accuracy_policy(chat_style)
        accuracy_profile_applied = bool(runtime_accuracy_policy.get("accuracy_profile_applied"))
        normalized_chat_style = runtime_accuracy_policy.get("chat_style") or "balanced"
        conf_threshold = float(self.settings.get("agentic_conf_threshold", 80.0) or 80.0)
        if runtime_accuracy_policy.get("conf_threshold_override") is not None:
            conf_threshold = float(runtime_accuracy_policy.get("conf_threshold_override"))
        max_iters = int(self.settings.get("agentic_max_iters", 2) or 2)
        if runtime_accuracy_policy.get("max_iters_override") is not None:
            max_iters = int(runtime_accuracy_policy.get("max_iters_override"))
        max_iters = max(1, min(max_iters, 5))
        effective_mode = retrieval_mode or self.settings.get("retrieval_mode", "hybrid")
        collection_name = f"kb_{kb_id}"

        history_text = self._build_history_text(history)
        agent_trace = {"plan": []}
        base_queries = rewrite_queries if rewrite_queries else [question]

        # ; agentic 
        if effective_mode != "agentic":
            agent_trace["plan"].append(
                {
                    "iteration": 1,
                    "retrieval_mode": effective_mode,
                    "use_query_rewrite": rewrite_enabled,
                    "need_supplemental": False,
                    "stop_if_conf_ge": conf_threshold,
                    "reason": "non_agentic_mode",
                }
            )
            round_start = time.perf_counter()
            retrieval_profile = retrieval_service.build_retrieval_profile(
                query=question,
                requested_mode=effective_mode,
                top_k=effective_top_k,
                vector_threshold=effective_vector_threshold,
                vector_weight=effective_vector_weight,
                keyword_threshold=effective_keyword_threshold,
            )
            round_mode = retrieval_profile.get("effective_mode", effective_mode)
            round_top_k = int(retrieval_profile.get("top_k", effective_top_k))
            round_vector_threshold = float(
                retrieval_profile.get("vector_threshold", effective_vector_threshold)
            )
            round_vector_weight = float(
                retrieval_profile.get("vector_weight", effective_vector_weight)
            )
            round_keyword_threshold = float(
                retrieval_profile.get("keyword_threshold", effective_keyword_threshold)
            )
            retrieval_queries = list(dict.fromkeys([q.strip() for q in base_queries if q and q.strip()]))
            if not retrieval_queries:
                retrieval_queries = [question]
            subquery_results = []
            max_workers = max(1, min(len(retrieval_queries), 4))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(
                        self._retrieve_documents,
                        kb_id,
                        query_text,
                        retrieval_mode=round_mode,
                        top_k=round_top_k,
                        vector_threshold=round_vector_threshold,
                        vector_weight=round_vector_weight,
                        keyword_threshold=round_keyword_threshold,
                    ): query_text
                    for query_text in retrieval_queries
                }
                for future in as_completed(future_map):
                    query_text = future_map[future]
                    try:
                        docs = future.result() or []
                        subquery_results.append((query_text, docs))
                    except Exception as e:
                        logger.warning("Sub-query retrieval failed for '%s': %s", query_text, e)

            filtered_docs = self._fuse_subquery_results(subquery_results, effective_top_k)
            merged_context_docs, merge_stats = self._merge_adjacent_chunks_for_context(filtered_docs)
            _, parent_docs = retrieval_service.expand_with_parent_context(
                collection_name, filtered_docs
            )
            context_docs = list(merged_context_docs) + list(parent_docs)
            context = self._build_llm_context(context_docs)

            full_answer = ""
            format_hint = self._build_dynamic_format_hint(
                question=question, docs=context_docs, confidence=None
            )
            for chunk in chain.stream(
                {
                    "context": context,
                    "question": question,
                    "history": history_text,
                    "format_hint": format_hint,
                }
            ):
                content = chunk.content
                if content:
                    full_answer += content
                    yield {"type": "content", "content": content}
            sources = self._extract_citations(filtered_docs)
            eval_result = {}
            confidence = 0.0
            try:
                eval_result = answer_evaluator_service.evaluate_answer(
                    question=question,
                    answer=full_answer,
                    sources=sources,
                    mode=effective_mode,
                    chat_style=normalized_chat_style,
                )
                confidence = float(eval_result.get("final_score", 0.0) or 0.0)
            except Exception as e:
                logger.warning(f" agentic Failed: {e}")

            round_log = self._log_observability_round(
                kb_id=kb_id,
                question=question,
                retrieval_mode=round_mode,
                subqueries=retrieval_queries,
                retrieved_chunks=len(filtered_docs),
                context_chunks=len(context_docs),
                injected_parent_chunks=len(parent_docs),
                merged_context_blocks=merge_stats.get("merged_context_blocks", len(merged_context_docs)),
                merged_chunk_count=merge_stats.get("merged_chunk_count", 0),
                avg_merged_span=merge_stats.get("avg_merged_span", 0.0),
                confidence=confidence,
                iter_count=1,
                latency_ms=(time.perf_counter() - round_start) * 1000,
            )
            supplemental_triggered = False
            confidence_score = round(confidence, 2)
            passed_strict_thresholds = bool((eval_result or {}).get("qualified", False))
            applied_thresholds = self._resolve_applied_thresholds(eval_result)
            yield {
                "type": "done",
                "content": "",
                "sources": sources,
                "metadata": {
                    "kb_id": kb_id,
                    "question": question,
                    "retrieved_chunks": len(filtered_docs),
                    "context_chunks": len(context_docs),
                    "injected_parent_chunks": len(parent_docs),
                    "merged_context_blocks": int(merge_stats.get("merged_context_blocks", len(merged_context_docs))),
                    "merged_chunk_count": int(merge_stats.get("merged_chunk_count", 0)),
                    "avg_merged_span": float(merge_stats.get("avg_merged_span", 0.0)),
                    "query_rewrite_enabled": rewrite_enabled,
                    "query_rewrite_queries": rewrite_queries,
                    "subquery_count": len(base_queries),
                    "chat_style": normalized_chat_style,
                    "accuracy_profile_applied": accuracy_profile_applied,
                    "supplemental_retrieval_triggered": supplemental_triggered,
                    "supplemental_retrieval_triggered_label": "Yes" if supplemental_triggered else "No",
                    "final_confidence": confidence_score,
                    "confidence_score": confidence_score,
                    "answer_evaluation": eval_result,
                    "observability_rounds": [round_log],
                    "agent_trace": agent_trace,
                    "retrieval_profile": retrieval_profile,
                    "retrieval_mode": round_mode,
                    "total_chunks": len(filtered_docs),
                    "retrieval_metrics": {
                        "total_chunks": len(filtered_docs),
                        "supplemental_retrieval_triggered": supplemental_triggered,
                    },
                    "execution_profile": {
                        "requested_style": normalized_chat_style,
                        "accuracy_profile_applied": accuracy_profile_applied,
                    },
                    "quality_evaluation": {
                        "final_confidence_score": confidence_score,
                        "passed_strict_thresholds": passed_strict_thresholds,
                        "iter_count": 1,
                        "applied_thresholds": applied_thresholds,
                    },
                },
            }
            return

        final_answer = ""
        final_sources = []
        final_docs = []
        final_eval_result = {}
        iteration_scores = []
        supplemental_queries = []
        missing_points = []
        stop_reason = "max_iters_reached"
        observability_rounds = []
        current_confidence = None

        for iter_idx in range(max_iters):
            plan = self._plan_step(
                llm,
                question=question,
                history_text=history_text,
                iteration=iter_idx + 1,
                current_confidence=current_confidence,
                conf_threshold=conf_threshold,
                requested_mode=effective_mode,
            )
            agent_trace["plan"].append(plan)
            planner_mode = plan.get("retrieval_mode", "hybrid")

            if iter_idx == 0:
                planned_rewrite = bool(plan.get("use_query_rewrite", False))
                if planned_rewrite and not rewrite_queries:
                    rewrite_queries = query_rewrite_service.rewrite(question)
                base_queries = rewrite_queries if (planned_rewrite and rewrite_queries) else [question]

            round_start = time.perf_counter()
            retrieval_profile = retrieval_service.build_retrieval_profile(
                query=question,
                requested_mode=planner_mode,
                top_k=effective_top_k,
                vector_threshold=effective_vector_threshold,
                vector_weight=effective_vector_weight,
                keyword_threshold=effective_keyword_threshold,
            )
            round_mode = retrieval_profile.get("effective_mode", planner_mode)
            round_top_k = int(retrieval_profile.get("top_k", effective_top_k))
            round_vector_threshold = float(
                retrieval_profile.get("vector_threshold", effective_vector_threshold)
            )
            round_vector_weight = float(
                retrieval_profile.get("vector_weight", effective_vector_weight)
            )
            round_keyword_threshold = float(
                retrieval_profile.get("keyword_threshold", effective_keyword_threshold)
            )
            retrieval_queries = list(base_queries)
            if supplemental_queries:
                retrieval_queries.extend(supplemental_queries)
            retrieval_queries = list(dict.fromkeys([q.strip() for q in retrieval_queries if q and q.strip()]))
            if not retrieval_queries:
                retrieval_queries = [question]

            subquery_results = []
            max_workers = max(1, min(len(retrieval_queries), 4))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(
                        self._retrieve_documents,
                        kb_id,
                        query_text,
                        retrieval_mode=round_mode,
                        top_k=round_top_k,
                        vector_threshold=round_vector_threshold,
                        vector_weight=round_vector_weight,
                        keyword_threshold=round_keyword_threshold,
                    ): query_text
                    for query_text in retrieval_queries
                }
                for future in as_completed(future_map):
                    query_text = future_map[future]
                    try:
                        docs = future.result() or []
                        subquery_results.append((query_text, docs))
                    except Exception as e:
                        logger.warning("Supplemental retrieval failed for '%s': %s", query_text, e)

            filtered_docs = self._fuse_subquery_results(subquery_results, effective_top_k)
            merged_context_docs, merge_stats = self._merge_adjacent_chunks_for_context(filtered_docs)
            _, parent_docs = retrieval_service.expand_with_parent_context(
                collection_name, filtered_docs
            )
            context_docs = list(merged_context_docs) + list(parent_docs)
            context = self._build_llm_context(context_docs)
            answer_text = ""
            format_hint = self._build_dynamic_format_hint(
                question=question, docs=context_docs, confidence=current_confidence
            )
            for chunk in chain.stream(
                {
                    "context": context,
                    "question": question,
                    "history": history_text,
                    "format_hint": format_hint,
                }
            ):
                content = chunk.content
                if content:
                    answer_text += content

            sources = self._extract_citations(filtered_docs)
            eval_result = answer_evaluator_service.evaluate_answer(
                question=question,
                answer=answer_text,
                sources=sources,
                mode=effective_mode,
                chat_style=normalized_chat_style,
            )
            final_eval_result = eval_result or {}
            score = float(eval_result.get("final_score", 0.0) or 0.0)
            current_confidence = score
            iteration_scores.append(
                {
                    "iter": iter_idx + 1,
                    "score": score,
                    "threshold": conf_threshold,
                    "retrieval_profile": retrieval_profile,
                    "supplemental_queries": supplemental_queries,
                    "missing_points": missing_points,
                }
            )
            round_log = self._log_observability_round(
                kb_id=kb_id,
                question=question,
                retrieval_mode=round_mode,
                subqueries=retrieval_queries,
                retrieved_chunks=len(filtered_docs),
                context_chunks=len(context_docs),
                injected_parent_chunks=len(parent_docs),
                merged_context_blocks=merge_stats.get("merged_context_blocks", len(merged_context_docs)),
                merged_chunk_count=merge_stats.get("merged_chunk_count", 0),
                avg_merged_span=merge_stats.get("avg_merged_span", 0.0),
                confidence=score,
                iter_count=iter_idx + 1,
                latency_ms=(time.perf_counter() - round_start) * 1000,
            )
            observability_rounds.append(round_log)
            final_answer = answer_text
            final_sources = sources
            final_docs = filtered_docs

            stop_if_conf_ge = float(plan.get("stop_if_conf_ge", conf_threshold) or conf_threshold)
            min_stop_threshold = runtime_accuracy_policy.get("min_stop_threshold")
            if min_stop_threshold is not None:
                stop_if_conf_ge = max(stop_if_conf_ge, float(min_stop_threshold))
            if score >= stop_if_conf_ge:
                stop_reason = "threshold_met"
                break
            if iter_idx >= max_iters - 1:
                stop_reason = "max_iters_reached"
                break

            try:
                missing_points = self._generate_missing_points(llm, question, answer_text, sources)
                force_supplemental = (
                    bool(runtime_accuracy_policy.get("force_supplemental_when_below_threshold"))
                    and score < conf_threshold
                )
                if force_supplemental or bool(plan.get("need_supplemental", True)):
                    supplemental_queries = self._generate_supplemental_queries(llm, question, missing_points)
                else:
                    supplemental_queries = []
                if force_supplemental and not supplemental_queries:
                    supplemental_queries = [question]
            except Exception as e:
                logger.warning("Agentic reflection step failed: %s", e)
                stop_reason = "reflection_failed"
                break
            if not supplemental_queries:
                stop_reason = "no_supplemental_queries"
                break

        final_confidence = float(iteration_scores[-1].get("score", 0.0) if iteration_scores else 0.0)
        iter_count = len(iteration_scores)
        if (
            normalized_chat_style == "accurate"
            and iter_count >= 3
            and final_confidence < 88.0
        ):
            final_answer = "根据当前知识库检索到的文档，证据不足，无法准确回答该问题。"
            stop_reason = "strict_accuracy_abstain"

        if final_answer:
            yield {"type": "content", "content": final_answer}
        final_retrieval_profile = iteration_scores[-1].get("retrieval_profile", {}) if iteration_scores else {}
        supplemental_triggered = len(iteration_scores) > 1
        confidence_score = round(final_confidence, 2)
        passed_strict_thresholds = bool((final_eval_result or {}).get("qualified", False))
        applied_thresholds = self._resolve_applied_thresholds(final_eval_result)
        yield {
            "type": "done",
            "content": "",
            "sources": final_sources,
            "metadata": {
                "kb_id": kb_id,
                "question": question,
                "retrieved_chunks": len(final_docs),
                "context_chunks": int(observability_rounds[-1].get("context_chunks", len(final_docs))) if observability_rounds else len(final_docs),
                "injected_parent_chunks": int(observability_rounds[-1].get("injected_parent_chunks", 0)) if observability_rounds else 0,
                "merged_context_blocks": int(observability_rounds[-1].get("merged_context_blocks", len(final_docs))) if observability_rounds else len(final_docs),
                "merged_chunk_count": int(observability_rounds[-1].get("merged_chunk_count", 0)) if observability_rounds else 0,
                "avg_merged_span": float(observability_rounds[-1].get("avg_merged_span", 0.0)) if observability_rounds else 0.0,
                "query_rewrite_enabled": rewrite_enabled,
                "query_rewrite_queries": rewrite_queries,
                "subquery_count": len(base_queries),
                "chat_style": normalized_chat_style,
                "accuracy_profile_applied": accuracy_profile_applied,
                "agentic_conf_threshold": conf_threshold,
                "agentic_max_iters": max_iters,
                "agentic_iteration_scores": iteration_scores,
                "agentic_stop_reason": stop_reason,
                "supplemental_retrieval_triggered": supplemental_triggered,
                "supplemental_retrieval_triggered_label": "Yes" if supplemental_triggered else "No",
                "final_confidence": confidence_score,
                "confidence_score": confidence_score,
                "answer_evaluation": final_eval_result,
                "observability_rounds": observability_rounds,
                "agent_trace": agent_trace,
                "retrieval_profile": final_retrieval_profile,
                "retrieval_mode": final_retrieval_profile.get("effective_mode", effective_mode),
                "total_chunks": len(final_docs),
                "retrieval_metrics": {
                    "total_chunks": len(final_docs),
                    "supplemental_retrieval_triggered": supplemental_triggered,
                },
                "execution_profile": {
                    "requested_style": normalized_chat_style,
                    "accuracy_profile_applied": accuracy_profile_applied,
                },
                "quality_evaluation": {
                    "final_confidence_score": confidence_score,
                    "passed_strict_thresholds": passed_strict_thresholds,
                    "iter_count": int(iter_count or 1),
                    "applied_thresholds": applied_thresholds,
                },
            },
        }

    def _extract_citations(self, docs):
        sources = []
        for doc in docs:
            metadata = doc.metadata
            retrieval_type = metadata.get("retrieval_type")
            rerank_score = metadata.get("rerank_score", 0)
            vector_score = metadata.get("vector_score", 0)
            vector_raw_score = metadata.get("vector_raw_score", vector_score)
            keyword_score = metadata.get("keyword_score", 0)
            keyword_raw_score = metadata.get("keyword_raw_score", keyword_score)
            rrf_score = metadata.get("rrf_score", 0)
            chunk_level = metadata.get("chunk_level", "unknown")
            confidence_score = max(
                float(rerank_score or 0),
                float(vector_score or 0),
                float(keyword_score or 0),
                float(rrf_score or 0),
            )
            chunk_id = metadata.get("chunk_id")
            doc_id = metadata.get("doc_id")
            doc_name = metadata.get("doc_name")
            page = metadata.get("page")
            chunk_index = metadata.get("chunk_index")
            h1 = metadata.get("h1", "")
            h2 = metadata.get("h2", "")
            h3 = metadata.get("h3", "")
            section_title = metadata.get("section_title", "")
            parent_chunk_id = metadata.get("parent_chunk_id")
            file_type = metadata.get("file_type") or metadata.get("source_file_type")
            content = doc.page_content
            sources.append(
                {
                    "retrieval_type": retrieval_type,
                    "retrieval_mode": retrieval_type,
                    "rerank_score": round(rerank_score * 100, 2),
                    "vector_score": round(vector_score * 100, 2),
                    "vector_raw_score": round(vector_raw_score * 100, 2),
                    "keyword_score": round(keyword_score * 100, 2),
                    "keyword_raw_score": round(keyword_raw_score * 100, 2),
                    "bm25_score": round(keyword_score * 100, 2),
                    "rrf_score": round(rrf_score * 100, 2),
                    "fusion_score": round(rrf_score * 100, 2),
                    "confidence": round(confidence_score * 100, 2),
                    "chunk_level": chunk_level,
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page": page,
                    "chunk_index": chunk_index,
                    "h1": h1,
                    "h2": h2,
                    "h3": h3,
                    "section_title": section_title,
                    "parent_chunk_id": parent_chunk_id,
                    "file_type": file_type,
                    "content": content,
                }
            )
        return sources


rag_service = RAGService()

from app.utils.logger import get_logger
from app.services.vector_service import vector_service
from app.services.settings_service import settings_service
from app.services.bm25_cache_service import bm25_cache_service
from app.config import Config
from rank_bm25 import BM25Okapi
import numpy as np
from langchain_core.documents import Document
from app.utils.rerank_factory import RerankFactory
import re

logger = get_logger(__name__)
EN_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
EN_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "with",
}


class RetrievalService:
    def __init__(self):
        self.settings = settings_service.get()
        self.reranker = RerankFactory.create_reranker(self.settings)
        if self.reranker:
            logger.info("Document reranking is enabled")
        else:
            logger.warning("Document reranking is disabled. Using original retrieval order.")

    def _chunk_level(self, doc: Document) -> str:
        metadata = doc.metadata or {}
        level = str(metadata.get("chunk_level", "")).strip().lower()
        if level in {"child", "parent", "standard"}:
            return level
        return "unknown"

    def _chunk_policy(self) -> str:
        default_policy = getattr(Config, "RAG_RETRIEVAL_CHUNK_POLICY", "child_first")
        policy = str(self.settings.get("retrieval_chunk_policy", default_policy)).strip().lower()
        if policy not in {"child_only", "child_first", "mixed"}:
            return "child_first"
        return policy

    def _parent_score_penalty(self) -> float:
        default_penalty = float(getattr(Config, "RAG_PARENT_SCORE_PENALTY", 0.85))
        try:
            penalty = float(self.settings.get("parent_score_penalty", default_penalty))
        except Exception:
            penalty = default_penalty
        return max(0.1, min(penalty, 1.0))

    def _candidate_k(self, top_k: int) -> int:
        policy = self._chunk_policy()
        if policy == "child_only":
            multiplier = 8
        elif policy == "child_first":
            multiplier = 6
        else:
            multiplier = 4
        return max(top_k * multiplier, top_k + 12)

    def _score_factor_by_level(self, level: str) -> float:
        if level == "parent":
            return self._parent_score_penalty()
        if level == "standard":
            return 0.98
        if level == "unknown":
            return 0.95
        return 1.0

    def _apply_chunk_policy(self, docs_with_scores, top_k: int):
        policy = self._chunk_policy()
        if policy == "mixed":
            return docs_with_scores
        child_docs = [
            (doc, score)
            for doc, score in docs_with_scores
            if self._chunk_level(doc) == "child"
        ]
        if policy == "child_only":
            return child_docs
        if len(child_docs) >= top_k:
            return child_docs
        standard_docs = [
            (doc, score)
            for doc, score in docs_with_scores
            if self._chunk_level(doc) == "standard"
        ]
        parent_docs = [
            (doc, score)
            for doc, score in docs_with_scores
            if self._chunk_level(doc) == "parent"
        ]
        unknown_docs = [
            (doc, score)
            for doc, score in docs_with_scores
            if self._chunk_level(doc) not in {"child", "standard", "parent"}
        ]
        return child_docs + standard_docs + parent_docs + unknown_docs

    def _doc_key(self, doc: Document):
        metadata = doc.metadata or {}
        chunk_id = metadata.get("id") or metadata.get("chunk_id")
        if chunk_id:
            return str(chunk_id)
        doc_id = metadata.get("doc_id")
        chunk_index = metadata.get("chunk_index")
        if doc_id is not None and chunk_index is not None:
            return f"{doc_id}_{chunk_index}"
        return f"{doc_id}_{(doc.page_content or '')[:120]}"

    def _dedup_docs_with_scores(self, docs_with_scores):
        seen = set()
        deduped = []
        for doc, score in docs_with_scores:
            key = self._doc_key(doc)
            if key in seen:
                continue
            seen.add(key)
            deduped.append((doc, score))
        return deduped

    def _fetch_docs_by_ids(self, collection_name: str, ids: list[str]) -> list[Document]:
        target_ids = [str(x).strip() for x in (ids or []) if str(x).strip()]
        if not target_ids:
            return []
        vector_store = vector_service.get_or_create_collection(collection_name)
        docs = []
        try:
            if hasattr(vector_store, "get_by_ids"):
                docs = vector_store.get_by_ids(target_ids) or []
        except Exception as e:
            logger.debug(f"Failed to get context chunks by IDs, trying fallback:  {e}")
        if docs:
            return docs
        # Chroma 
        try:
            if hasattr(vector_store, "_collection"):
                result = vector_store._collection.get(
                    ids=target_ids, include=["documents", "metadatas"]
                )
                ids_found = result.get("ids") or []
                docs_found = result.get("documents") or []
                metas = result.get("metadatas") or []
                fallback_docs = []
                for idx, chunk_id in enumerate(ids_found):
                    text = docs_found[idx] if idx < len(docs_found) else ""
                    meta = metas[idx] if idx < len(metas) else {}
                    meta = dict(meta or {})
                    meta.setdefault("id", chunk_id)
                    fallback_docs.append(Document(page_content=text or "", metadata=meta))
                return fallback_docs
        except Exception as e:
            logger.warning(f"Failed to fetch context chunks by IDs:  {e}")
        return []

    def expand_with_parent_context(self, collection_name: str, docs: list[Document]):
        if not docs:
            return [], []
        default_parent_ctx = int(getattr(Config, "RAG_CONTEXT_PARENT_TOP_N", 2) or 2)
        max_parent_ctx = int(
            self.settings.get("context_parent_top_n", default_parent_ctx)
            or default_parent_ctx
        )
        if max_parent_ctx <= 0:
            return list(docs), []
        existing_ids = {
            str((doc.metadata or {}).get("id") or (doc.metadata or {}).get("chunk_id") or "").strip()
            for doc in docs
        }
        parent_ids = []
        seen_parent = set()
        for doc in docs:
            metadata = doc.metadata or {}
            if self._chunk_level(doc) != "child":
                continue
            parent_id = str(metadata.get("parent_chunk_id") or "").strip()
            if not parent_id or parent_id in seen_parent or parent_id in existing_ids:
                continue
            seen_parent.add(parent_id)
            parent_ids.append(parent_id)
            if len(parent_ids) >= max_parent_ctx:
                break
        if not parent_ids:
            return list(docs), []
        parent_docs_raw = self._fetch_docs_by_ids(collection_name, parent_ids)
        parent_map = {}
        for parent_doc in parent_docs_raw:
            meta = dict(parent_doc.metadata or {})
            chunk_id = str(meta.get("id") or meta.get("chunk_id") or "").strip()
            if not chunk_id:
                continue
            meta["chunk_level"] = "parent"
            meta["retrieval_type"] = "parent_context"
            meta["context_injected"] = True
            parent_doc.metadata = meta
            parent_map[chunk_id] = parent_doc
        parent_docs = [parent_map[pid] for pid in parent_ids if pid in parent_map]
        return list(docs) + parent_docs, parent_docs
		
    def vector_search(self, collection_name, query, top_k=None, score_threshold=None, rerank=True):
        vector_store = vector_service.get_or_create_collection(collection_name)
        # Using ,Using 
        if top_k is None:
            top_k = int(self.settings.get("top_k", "15"))
        if score_threshold is None:
            score_threshold = float(self.settings.get("vector_threshold", "0.05"))
        #  0  1 
        score_threshold = max(0.0, min(score_threshold, 1.0))
        # :, child/parent , parent .
        candidate_k = self._candidate_k(top_k)
        results = vector_store.similarity_search_with_score(query=query, k=candidate_k)
        docs_with_scores = []
        for doc, distance in results:
            # distance ,,
            # ,score  0-1,
            # distance  0,score  1 
            # distance None,score None 0,
            # score 
            vector_score_raw = 1.0 / (1.0 + float(distance))
            level = self._chunk_level(doc)
            vector_score = vector_score_raw * self._score_factor_by_level(level)
            doc.metadata["chunk_level"] = level
            doc.metadata["vector_raw_score"] = vector_score_raw
            doc.metadata["vector_score_adjusted"] = vector_score
            doc.metadata["vector_score"] = vector_score
            doc.metadata["retrieval_type"] = "vector"
            docs_with_scores.append((doc, vector_score))
        # 
        docs_with_scores.sort(key=lambda x: x[1], reverse=True)
        docs_with_scores = self._dedup_docs_with_scores(docs_with_scores)
        docs_with_scores = self._apply_chunk_policy(docs_with_scores, top_k)
        # 
        filtered_docs = [
            (doc, score) for doc, score in docs_with_scores if score >= score_threshold
        ]
        #  top_k documents
        docs = [doc for doc, _ in filtered_docs][:top_k]
        if self.reranker and rerank:
            docs = self._apply_rerank(query, docs, top_k)
        logger.info(f"Vector retrieval returned {len(docs)}documents")
        return docs

    def _apply_rerank(self, query, docs, top_k):
        if not self.reranker or not docs:
            if not self.reranker:
                logger.info(f"Reranker instance not found. Skipping reranking.")
            else:
                logger.info(f"No documents retrieved")
            return docs
        try:
            reranked = self.reranker.rerank(query, docs, top_k=top_k)
            for doc, rerank_score in reranked:
                doc.metadata["rerank_score"] = rerank_score
            logger.info(f"Reranking applied to {len(reranked)}documents")
            return [doc for doc, _ in reranked]
        except Exception as e:
            logger.error(f"Error while applying reranking: {str(e)}")
            return docs

    def _tokenize_english(self, text: str):
        """Tokenize text for BM25 keyword retrieval with English tokens."""
        words = EN_TOKEN_RE.findall((text or "").lower())
        return [word for word in words if len(word) > 1 and word not in EN_STOPWORDS]

    def _detect_query_intent(self, query: str) -> str:
        text = (query or "").strip().lower()
        if not text:
            return "factual"
        comparison_markers = ["compare", "difference", "vs", "versus", "tradeoff"]
        procedural_markers = [
            "how to",
            "steps",
            "process",
            "setup",
            "install",
            "deploy",
            "configure",
        ]
        definition_markers = ["what is", "definition", "meaning", "concept"]
        synthesis_markers = [
            "goals",
            "in detail",
            "summarize",
            "summary",
            "overview",
            "explain",
        ]
        if any(k in text for k in comparison_markers):
            return "comparison"
        if any(k in text for k in procedural_markers):
            return "procedural"
        if any(k in text for k in definition_markers):
            return "definition"
        if any(k in text for k in synthesis_markers):
            return "synthesis"
        # or
        if re.search(r"\b(v?\d+(\.\d+)*)\b", text):
            return "factual"
        return "factual"

    def _build_keyword_corpus(self, collection_name):
        vector_store = vector_service.get_or_create_collection(collection_name)
        if not hasattr(vector_store, "_collection"):
            logger.warning("BM25 corpus unavailable because collection object is missing: %s", collection_name)
            return [], []
        results = vector_store._collection.get(include=["documents", "metadatas"])
        chroma_documents = results.get("documents") or []
        metadatas = results.get("metadatas") or []
        if not chroma_documents:
            return [], []
        langchain_docs = []
        for idx, chroma_document in enumerate(chroma_documents):
            if not chroma_document or not str(chroma_document).strip():
                continue
            meta = metadatas[idx] if idx < len(metadatas) else {}
            langchain_docs.append(
                Document(
                    page_content=chroma_document,
                    metadata=meta or {},
                )
            )
        if not langchain_docs:
            return [], []
        filtered_pairs = []
        for doc in langchain_docs:
            tokens = self._tokenize_english(doc.page_content)
            if tokens:
                filtered_pairs.append((doc, tokens))
        if not filtered_pairs:
            return [], []
        docs = [doc for doc, _ in filtered_pairs]
        tokenized_docs = [tokens for _, tokens in filtered_pairs]
        return docs, tokenized_docs

    def _load_or_build_bm25_index(self, collection_name):
        cache_payload = bm25_cache_service.get(collection_name)
        if cache_payload:
            docs_payload = cache_payload.get("docs") or []
            tokenized_docs = cache_payload.get("tokenized_docs") or []
            bm25 = cache_payload.get("bm25")
            if bm25 and len(docs_payload) == len(tokenized_docs):
                docs = [
                    Document(
                        page_content=item.get("page_content", ""),
                        metadata=item.get("metadata") or {},
                    )
                    for item in docs_payload
                ]
                if len(docs) == len(tokenized_docs):
                    logger.info("Loaded BM25 cache for %s with %s documents", collection_name, len(docs))
                    return docs, bm25
            logger.info("BM25 cache is invalid for %s; rebuilding index", collection_name)
            bm25_cache_service.invalidate(collection_name)
        docs, tokenized_docs = self._build_keyword_corpus(collection_name)
        if not tokenized_docs:
            return [], None
        bm25 = BM25Okapi(tokenized_docs)
        bm25_cache_service.set(
            collection_name,
            {
                "docs": [
                    {"page_content": doc.page_content, "metadata": doc.metadata}
                    for doc in docs
                ],
                "tokenized_docs": tokenized_docs,
                "bm25": bm25,
            },
        )
        logger.info("Built BM25 index for %s with %s documents", collection_name, len(docs))
        return docs, bm25

    def build_retrieval_profile(
        self,
        *,
        query: str,
        requested_mode: str,
        top_k: int,
        vector_threshold: float,
        vector_weight: float,
        keyword_threshold: float,
    ) -> dict:
        intent = self._detect_query_intent(query)
        profile = {
            "intent": intent,
            "requested_mode": requested_mode,
            "effective_mode": requested_mode,
            "top_k": int(top_k),
            "vector_threshold": float(vector_threshold),
            "vector_weight": float(vector_weight),
            "keyword_threshold": float(keyword_threshold),
            "chunk_policy": self._chunk_policy(),
            "parent_score_penalty": self._parent_score_penalty(),
            "reason": "default",
        }
        if requested_mode not in {"vector", "keyword", "hybrid", "agentic"}:
            profile["effective_mode"] = "hybrid"
            profile["reason"] = "unknown_mode_fallback"
            return profile
        if requested_mode in {"vector", "keyword"}:
            profile["reason"] = "explicit_mode"
            return profile
        #  hybrid/agentic Retrieval Mode
        if intent == "definition":
            profile["effective_mode"] = "hybrid"
            profile["top_k"] = max(8, min(int(top_k), 15))
            profile["vector_weight"] = max(0.25, min(float(vector_weight), 0.55))
            profile["vector_threshold"] = max(0.0, min(float(vector_threshold), 0.2))
            profile["keyword_threshold"] = max(0.20, min(float(keyword_threshold), 0.5))
            profile["reason"] = "definition_prefers_balanced_hybrid"
        elif intent == "comparison":
            profile["effective_mode"] = "hybrid"
            profile["top_k"] = max(10, min(int(top_k), 15))
            profile["vector_weight"] = max(0.25, min(float(vector_weight), 0.55))
            profile["vector_threshold"] = max(0.0, min(float(vector_threshold), 0.2))
            profile["keyword_threshold"] = max(0.15, min(float(keyword_threshold), 0.5))
            profile["reason"] = "comparison_needs_broader_recall"
        elif intent == "procedural":
            profile["effective_mode"] = "keyword"
            profile["top_k"] = max(8, min(int(top_k), 15))
            profile["keyword_threshold"] = max(0.20, min(float(keyword_threshold), 0.5))
            profile["reason"] = "procedural_prefers_keyword_precision"
        elif intent == "synthesis":
            profile["effective_mode"] = "hybrid"
            profile["top_k"] = max(12, min(int(top_k), 15))
            profile["vector_weight"] = max(0.25, min(float(vector_weight), 0.55))
            profile["vector_threshold"] = max(0.0, min(float(vector_threshold), 0.2))
            profile["keyword_threshold"] = max(0.15, min(float(keyword_threshold), 0.5))
            profile["reason"] = "synthesis_needs_broader_recall"
        else:
            profile["effective_mode"] = "hybrid"
            profile["reason"] = "factual_prefers_hybrid"
        return profile

    def keyword_search(self, collection_name, query, top_k=None, score_threshold=None, rerank=True):
        # Using ,Using 
        if top_k is None:
            top_k = int(self.settings.get("top_k", "15"))
        if score_threshold is None:
            score_threshold = float(self.settings.get("keyword_threshold", "0.5"))
        #  0  1 
        score_threshold = max(0.0, min(score_threshold, 1.0))
        langchain_docs, bm25 = self._load_or_build_bm25_index(collection_name)
        if not langchain_docs or bm25 is None:
            logger.warning("BM25 index unavailable for collection: %s", collection_name)
            return []
        # 
        query_tokens = self._tokenize_english(query)
        # documentsBM25
        scores = bm25.get_scores(query_tokens)
        # ,[0,1]
        max_score = (
            float(np.max(scores)) if len(scores) > 0 and np.max(scores) > 0 else 1.0
        )
        # BM25 [1,2,3,4,5]  /5 = [0.2,,,,1]
        normalized_scores = scores / max_score if max_score > 0 else scores
        # ,, parent  child .
        candidate_k = self._candidate_k(top_k)
        top_incices = np.argsort(normalized_scores)[::-1][:candidate_k]
        # 
        docs_with_scores = []
        # 
        for idx in top_incices:
            normalized_score = float(normalized_scores[idx])
            normalized_score = max(0.0, min(1.0, normalized_score))
            doc = langchain_docs[idx]
            level = self._chunk_level(doc)
            adjusted_score = normalized_score * self._score_factor_by_level(level)
            # 
            if adjusted_score >= score_threshold:
                doc.metadata["chunk_level"] = level
                doc.metadata["keyword_raw_score"] = normalized_score
                doc.metadata["keyword_score_adjusted"] = adjusted_score
                doc.metadata["keyword_score"] = adjusted_score
                doc.metadata["retrieval_type"] = "keyword"
                docs_with_scores.append((doc, adjusted_score))
        # 
        docs_with_scores.sort(key=lambda x: x[1], reverse=True)
        docs_with_scores = self._dedup_docs_with_scores(docs_with_scores)
        docs_with_scores = self._apply_chunk_policy(docs_with_scores, top_k)
        # 
        filtered_docs = [
            (doc, score) for doc, score in docs_with_scores if score >= score_threshold
        ]
        #  top_k documents
        docs = [doc for doc, _ in filtered_docs][:top_k]
        if self.reranker and rerank:
            docs = self._apply_rerank(query, docs, top_k)
        logger.info(f"BM25 keyword retrieval returned {len(docs)} documents")
        return docs

    def hybrid_search(self, collection_name, query, top_k=None, vector_weight=None, vector_threshold=None, keyword_threshold=None, rrf_k=60):
        """
         Using  RRF Vector RetrievalKeyword Retrieval
        """
        # Using ,Using 
        if top_k is None:
            top_k = int(self.settings.get("top_k", "15"))
        if vector_weight is None:
            vector_weight = float(self.settings.get("vector_weight", "0.3"))
        if vector_threshold is None:
            vector_threshold = float(self.settings.get("vector_threshold", "0.05"))
        if keyword_threshold is None:
            keyword_threshold = float(self.settings.get("keyword_threshold", "0.5"))
        
        #  0  1 
        vector_weight = max(0.0, min(vector_weight, 1.0))
        vector_threshold = max(0.0, min(vector_threshold, 1.0))
        keyword_threshold = max(0.0, min(keyword_threshold, 1.0))
        
        # Vector Retrieval,Vector Retrieval
        vector_results = self.vector_search(
            collection_name=collection_name, 
            query=query, 
            top_k=top_k,
            score_threshold=vector_threshold,
            rerank=True
        )
        # ,
        keyword_results = self.keyword_search(
            collection_name=collection_name, 
            query=query, 
            top_k=top_k,
            score_threshold=keyword_threshold,
            rerank=True
        )
        # 
        doc_ranks = {}
        # Vector Retrieval,
        for rank, doc in enumerate(vector_results, start=1):
            # Uploaddocument,splitID
            chunk_id = doc.metadata.get("id")
            # ID,
            if chunk_id not in doc_ranks:
                doc_ranks[chunk_id] = {"doc": doc}
            # doc_id
            doc_ranks[chunk_id]["vector_rank"] = rank
            # 
            doc_ranks[chunk_id]["vector_score"] = doc.metadata.get("vector_score", 0)

            # Vector Retrieval,
        for rank, doc in enumerate(keyword_results, start=1):
            # Uploaddocument,splitID
            chunk_id = doc.metadata.get("id")
            # ID,
            if chunk_id not in doc_ranks:
                doc_ranks[chunk_id] = {"doc": doc}
            # doc_id
            doc_ranks[chunk_id]["keyword_rank"] = rank
            # 
            doc_ranks[chunk_id]["keyword_score"] = doc.metadata.get("keyword_score", 0)
        #  0  1 
        keyword_weight = 1 - vector_weight
        # , RRF 
        for chunk_id, rank_info in doc_ranks.items():
            # 
            vector_rank = rank_info.get("vector_rank", rrf_k + 1)
            # 
            keyword_rank = rank_info.get("keyword_rank", rrf_k + 1)
            #  RRF 
            rrf_score = 0.0
            #  = Vector Weight / (rrk  + Vector Retrieval) +  / (rrk  + )
            rrf_score += vector_weight / (rrf_k + vector_rank)
            rrf_score += keyword_weight / (rrf_k + keyword_rank)
            doc_ranks[chunk_id]["rrf_score"] = rrf_score
        # 
        combined_results = [
            (chunk_id, rank_info) for chunk_id, rank_info in doc_ranks.items()
        ]
        #  RRF ,
        combined_results.sort(key=lambda x: x[1].get("rrf_score", 0), reverse=True)
        docs = []
        for chunk_id, rank_info in combined_results[:top_k]:
            doc = rank_info["doc"]
            doc.metadata["vector_score"] = rank_info.get("vector_score", 0)
            doc.metadata["keyword_score"] = rank_info.get("keyword_score", 0)
            doc.metadata["rrf_score"] = rank_info.get("rrf_score", 0)
            doc.metadata["retrieval_type"] = "hybrid"
            docs.append(doc)
        logger.info(f"Hybrid Retrieval (RRF):{len(docs)}documents")
        if self.reranker:
            docs = self._apply_rerank(query, docs, top_k)
        return docs


retrieval_service = RetrievalService()

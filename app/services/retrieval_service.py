from app.utils.logger import get_logger
from app.services.vector_service import vector_service
from app.services.settings_service import settings_service
from app.services.bm25_cache_service import bm25_cache_service
from app.config import Config
from rank_bm25 import BM25Okapi
import jieba
import numpy as np
from langchain_core.documents import Document
from app.utils.rerank_factory import RerankFactory
import re

logger = get_logger(__name__)


class RetrievalService:
    def __init__(self):
        self.settings = settings_service.get()
        self.reranker = RerankFactory.create_reranker(self.settings)
        if self.reranker:
            logger.info("文档重排序已启用")
        else:
            logger.warning("文档重排序未启用，将使用原始检索排序结果")

    def _chunk_level(self, doc: Document) -> str:
        metadata = doc.metadata or {}
        level = str(metadata.get("chunk_level", "")).strip().lower()
        if level in {"child", "parent"}:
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
        if level == "unknown":
            return 0.95
        return 1.0

    def _apply_chunk_policy(self, docs_with_scores, top_k: int):
        policy = self._chunk_policy()
        if policy == "mixed":
            return docs_with_scores
        child_docs = [(doc, score) for doc, score in docs_with_scores if self._chunk_level(doc) == "child"]
        if policy == "child_only":
            return child_docs
        if len(child_docs) >= top_k:
            return child_docs
        fallback_docs = [(doc, score) for doc, score in docs_with_scores if self._chunk_level(doc) != "child"]
        return child_docs + fallback_docs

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
            logger.debug(f"get_by_ids 获取上下文块失败，尝试降级: {e}")
        if docs:
            return docs
        # Chroma 降级路径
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
            logger.warning(f"按ID补充上下文块失败: {e}")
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
        # 使用传入的参数，如果没有则使用系统默认值
        if top_k is None:
            top_k = int(self.settings.get("top_k", "15"))
        if score_threshold is None:
            score_threshold = float(self.settings.get("vector_threshold", "0.05"))
        # 把向量相似度的阈值限定在 0 到 1 之间
        score_threshold = max(0.0, min(score_threshold, 1.0))
        # 层级感知检索：先扩大候选池，再按 child/parent 策略重排，避免 parent 抢占前排。
        candidate_k = self._candidate_k(top_k)
        results = vector_store.similarity_search_with_score(query=query, k=candidate_k)
        docs_with_scores = []
        for doc, distance in results:
            # distance 其实是一个相似度的距离，一般来距离越近，越小越相似
            # 对分数进行归一化处理并加入元数据，score 取值范围 0-1，越大越相似
            # distance 是 0，score 就是 1 就是最相似
            # distance 正无穷大，score 无限接近 0，最不相似
            # score 越大越相似
            vector_score_raw = 1.0 / (1.0 + float(distance))
            level = self._chunk_level(doc)
            vector_score = vector_score_raw * self._score_factor_by_level(level)
            doc.metadata["chunk_level"] = level
            doc.metadata["vector_raw_score"] = vector_score_raw
            doc.metadata["vector_score_adjusted"] = vector_score
            doc.metadata["vector_score"] = vector_score
            doc.metadata["retrieval_type"] = "vector"
            docs_with_scores.append((doc, vector_score))
        # 按相似度从高到底排序
        docs_with_scores.sort(key=lambda x: x[1], reverse=True)
        docs_with_scores = self._dedup_docs_with_scores(docs_with_scores)
        docs_with_scores = self._apply_chunk_policy(docs_with_scores, top_k)
        # 根据阈值过滤掉低于阈值的文档
        filtered_docs = [
            (doc, score) for doc, score in docs_with_scores if score >= score_threshold
        ]
        # 仅仅保留前 top_k 个文档
        docs = [doc for doc, _ in filtered_docs][:top_k]
        if self.reranker and rerank:
            docs = self._apply_rerank(query, docs, top_k)
        logger.info(f"向量检索：检索到{len(docs)}个文档")
        return docs

    def _apply_rerank(self, query, docs, top_k):
        if not self.reranker or not docs:
            if not self.reranker:
                logger.info(f"文档重排序实例不存在，跳过重排序")
            else:
                logger.info(f"检索到的文档为空")
            return docs
        try:
            reranked = self.reranker.rerank(query, docs, top_k=top_k)
            for doc, rerank_score in reranked:
                doc.metadata["rerank_score"] = rerank_score
            logger.info(f"已经应用了文档重排序:{len(reranked)}个文档进行了重排序")
            return [doc for doc, _ in reranked]
        except Exception as e:
            logger.error(f"应用重排序出现错误:{str(e)}")
            return docs

    def _tokenize_chinese(self, text: str):
        """
        中文分词（使用 jieba）

        Args:
            text: 输入文本

        Returns:
            分词后的词列表
        """
        # 使用 jieba 分词
        words = jieba.lcut(text)
        # 去除停用词和单字
        stopwords = set(
            [
                "的",
                "了",
                "在",
                "是",
                "和",
                "有",
                "与",
                "对",
                "等",
                "为",
                "也",
                "就",
                "都",
                "要",
                "可以",
                "会",
                "能",
                "而",
                "及",
                "与",
                "或",
            ]
        )
        tokens = [
            word.strip()
            for word in words
            if len(word.strip()) > 1 and word.strip() not in stopwords
        ]
        return tokens

    def _detect_query_intent(self, query: str) -> str:
        text = (query or "").strip().lower()
        if not text:
            return "factual"
        comparison_markers = [
            "区别",
            "对比",
            "比较",
            "差异",
            "vs",
            "versus",
            "compare",
            "difference",
        ]
        procedural_markers = [
            "如何",
            "怎么",
            "步骤",
            "流程",
            "操作",
            "配置",
            "安装",
            "部署",
            "process",
            "steps",
            "how to",
        ]
        definition_markers = [
            "是什么",
            "定义",
            "含义",
            "概念",
            "what is",
            "definition",
        ]
        synthesis_markers = [
            "详细",
            "详细说明",
            "详述",
            "总结",
            "概述",
            "全面",
            "整体",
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
        # 实体或版本类问题默认事实查找
        if re.search(r"\b(v?\d+(\.\d+)*)\b", text):
            return "factual"
        return "factual"

    def _build_keyword_corpus(self, collection_name):
        vector_store = vector_service.get_or_create_collection(collection_name)
        if not hasattr(vector_store, "_collection"):
            logger.warning(f"BM25 关键词检索：集合{collection_name}不支持底层集合读取，返回空结果")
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
            tokens = self._tokenize_chinese(doc.page_content)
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
                    logger.info(f"BM25 关键词检索：命中缓存，集合={collection_name}, 文档数={len(docs)}")
                    return docs, bm25
            logger.info(f"BM25 关键词检索：缓存损坏或结构变更，重建索引。集合={collection_name}")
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
        logger.info(f"BM25 关键词检索：索引已重建并缓存，集合={collection_name}, 文档数={len(docs)}")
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
        # 对 hybrid/agentic 的轮内检索模式和参数进行路由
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
        # 使用传入的参数，如果没有则使用系统默认值
        if top_k is None:
            top_k = int(self.settings.get("top_k", "15"))
        if score_threshold is None:
            score_threshold = float(self.settings.get("keyword_threshold", "0.5"))
        # 把关键字相似度的阈值限定在 0 到 1 之间
        score_threshold = max(0.0, min(score_threshold, 1.0))
        langchain_docs, bm25 = self._load_or_build_bm25_index(collection_name)
        if not langchain_docs or bm25 is None:
            logger.warning(f"BM25 关键词检索：集合{collection_name}中没有可用文档，返回空结果")
            return []
        # 对查询语句进行中文分词
        query_tokens = self._tokenize_chinese(query)
        # 获取每个文档与查询的BM25分数
        scores = bm25.get_scores(query_tokens)
        # 计算分数最大值，用于归一化分数到[0,1]之间
        max_score = (
            float(np.max(scores)) if len(scores) > 0 and np.max(scores) > 0 else 1.0
        )
        # 归一化BM25分数 [1,2,3,4,5]  /5 = [0.2,,,,1]
        normalized_scores = scores / max_score if max_score > 0 else scores
        # 先扩大候选池，再应用层级策略，避免 parent 与 child 混排干扰。
        candidate_k = self._candidate_k(top_k)
        top_incices = np.argsort(normalized_scores)[::-1][:candidate_k]
        # 初始化结果列表
        docs_with_scores = []
        # 遍历候选索引列表
        for idx in top_incices:
            normalized_score = float(normalized_scores[idx])
            normalized_score = max(0.0, min(1.0, normalized_score))
            doc = langchain_docs[idx]
            level = self._chunk_level(doc)
            adjusted_score = normalized_score * self._score_factor_by_level(level)
            # 只保留分数高于阈值的文档
            if adjusted_score >= score_threshold:
                doc.metadata["chunk_level"] = level
                doc.metadata["keyword_raw_score"] = normalized_score
                doc.metadata["keyword_score_adjusted"] = adjusted_score
                doc.metadata["keyword_score"] = adjusted_score
                doc.metadata["retrieval_type"] = "keyword"
                docs_with_scores.append((doc, adjusted_score))
        # 按相似度从高到底排序
        docs_with_scores.sort(key=lambda x: x[1], reverse=True)
        docs_with_scores = self._dedup_docs_with_scores(docs_with_scores)
        docs_with_scores = self._apply_chunk_policy(docs_with_scores, top_k)
        # 只保留分数高于阈值的文档
        filtered_docs = [
            (doc, score) for doc, score in docs_with_scores if score >= score_threshold
        ]
        # 仅仅保留前 top_k 个文档
        docs = [doc for doc, _ in filtered_docs][:top_k]
        if self.reranker and rerank:
            docs = self._apply_rerank(query, docs, top_k)
        logger.info(f"BM25 关键词本文检索：检索到{len(docs)}个文档")
        return docs

    def hybrid_search(self, collection_name, query, top_k=None, vector_weight=None, vector_threshold=None, keyword_threshold=None, rrf_k=60):
        """
        融合检索 使用 RRF 融合向量检索和全文检索
        """
        # 使用传入的参数，如果没有则使用系统默认值
        if top_k is None:
            top_k = int(self.settings.get("top_k", "15"))
        if vector_weight is None:
            vector_weight = float(self.settings.get("vector_weight", "0.3"))
        if vector_threshold is None:
            vector_threshold = float(self.settings.get("vector_threshold", "0.05"))
        if keyword_threshold is None:
            keyword_threshold = float(self.settings.get("keyword_threshold", "0.5"))
        
        # 把权重和阈值限定在 0 到 1 之间
        vector_weight = max(0.0, min(vector_weight, 1.0))
        vector_threshold = max(0.0, min(vector_threshold, 1.0))
        keyword_threshold = max(0.0, min(keyword_threshold, 1.0))
        
        # 调用向量检索方法，得到向量检索结果
        vector_results = self.vector_search(
            collection_name=collection_name, 
            query=query, 
            top_k=top_k,
            score_threshold=vector_threshold,
            rerank=True
        )
        # 调用关键词检索方法，得到关键词检索结果
        keyword_results = self.keyword_search(
            collection_name=collection_name, 
            query=query, 
            top_k=top_k,
            score_threshold=keyword_threshold,
            rerank=True
        )
        # 创建字典用于存储文本及其排名信息
        doc_ranks = {}
        # 遍历向量检索结果，记录排名及分数
        for rank, doc in enumerate(vector_results, start=1):
            # 其实是上传的文档document,用split分割后得到的文本分块存到向量库中的分块ID
            chunk_id = doc.metadata.get("id")
            # 如果文档ID不在字典中，则进行初始化
            if chunk_id not in doc_ranks:
                doc_ranks[chunk_id] = {"doc": doc}
            # 记录此doc_id对应的文档在向量结果列表中的排名
            doc_ranks[chunk_id]["vector_rank"] = rank
            # 再记录一下向量结果中此文档的对应的分数
            doc_ranks[chunk_id]["vector_score"] = doc.metadata.get("vector_score", 0)

            # 遍历向量检索结果，记录排名及分数
        for rank, doc in enumerate(keyword_results, start=1):
            # 其实是上传的文档document,用split分割后得到的文本分块存到向量库中的分块ID
            chunk_id = doc.metadata.get("id")
            # 如果文档ID不在字典中，则进行初始化
            if chunk_id not in doc_ranks:
                doc_ranks[chunk_id] = {"doc": doc}
            # 记录此doc_id对应的文档在向量结果列表中的排名
            doc_ranks[chunk_id]["keyword_rank"] = rank
            # 再记录一下向量结果中此文档的对应的分数
            doc_ranks[chunk_id]["keyword_score"] = doc.metadata.get("keyword_score", 0)
        # 把关键字的权重限定在 0 到 1 之间
        keyword_weight = 1 - vector_weight
        # 遍历所有的文档，计算 RRF 融合分数
        for chunk_id, rank_info in doc_ranks.items():
            # 获取向量排名
            vector_rank = rank_info.get("vector_rank", rrf_k + 1)
            # 获取关键词排名
            keyword_rank = rank_info.get("keyword_rank", rrf_k + 1)
            # 初始化 RRF 分数
            rrf_score = 0.0
            # 融合分数 = 向量检索权重 / (rrk 平滑常数 + 向量检索出结果的排名) + 关键字检索权重 / (rrk 平滑常数 + 关键字检索出的结果的排名)
            rrf_score += vector_weight / (rrf_k + vector_rank)
            rrf_score += keyword_weight / (rrf_k + keyword_rank)
            doc_ranks[chunk_id]["rrf_score"] = rrf_score
        # 组装所有的文档以及其排名信息
        combined_results = [
            (chunk_id, rank_info) for chunk_id, rank_info in doc_ranks.items()
        ]
        # 最终的排序依据是 RRF 分数，从高到底进行排序
        combined_results.sort(key=lambda x: x[1].get("rrf_score", 0), reverse=True)
        docs = []
        for chunk_id, rank_info in combined_results[:top_k]:
            doc = rank_info["doc"]
            doc.metadata["vector_score"] = rank_info.get("vector_score", 0)
            doc.metadata["keyword_score"] = rank_info.get("keyword_score", 0)
            doc.metadata["rrf_score"] = rank_info.get("rrf_score", 0)
            doc.metadata["retrieval_type"] = "hybrid"
            docs.append(doc)
        logger.info(f"混合检索 (RRF):检索到{len(docs)}个文档")
        if self.reranker:
            docs = self._apply_rerank(query, docs, top_k)
        return docs


retrieval_service = RetrievalService()

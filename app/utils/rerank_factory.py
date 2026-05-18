from app.utils.logger import get_logger
from sentence_transformers import CrossEncoder
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

logger = get_logger(__name__)
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


class BaseReranker:
    def rerank(self, query, documents, top_k):
        raise NotImplementedError


class LocalReranker(BaseReranker):
    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL):
        self.model_name = model_name
        self.reranker = CrossEncoder(self.model_name)
        logger.info(f"CrossEncoder重排序模型已加载: {self.model_name}")

    def rerank(self, query, documents, top_k):
        if not documents:
            return []
        top_k = top_k or len(documents)
        try:
            # 构建输入对，每个文档和查询组成一组
            pairs = [[query, doc.page_content] for doc in documents]
            # 用cross-encoder这个模型计算每个对的相关性分数
            scores = self.reranker.predict(pairs)
            # 把分数转成列表
            scores = list(scores)
            scores_float = [float(score) for score in scores]
            # 计算分数是最小值
            min_score = min(scores_float) if scores_float else 0.0
            # 计算分数中的最大值
            max_score = max(scores_float) if scores_float else 1.0
            # 对分数进行归一化
            normalized_scores = [
                (
                    (score - min_score) / (max_score - min_score)
                    if max_score > min_score
                    else 0.0
                )
                for score in scores_float
            ]
            doc_scores = [
                (doc, max(0.0, min(1.0, score)))
                for doc, score in zip(documents, normalized_scores)
            ]
            doc_scores.sort(key=lambda x: x[1], reverse=True)
            logger.info(f"CrossEncoder重排序：已经重排序了{len(doc_scores)}个文档")
            return doc_scores[:top_k]
        except Exception as e:
            logger.error(f"CrossEncoder重排序出错:{str(e)}")
            return [(doc, 0.5) for doc in documents[:top_k]]


class RerankFactory:
    @staticmethod
    def _resolve_model_name(settings) -> str:
        # 优先级: settings > 环境变量 > 默认模型
        if isinstance(settings, dict):
            for key in ("reranker_model_name", "rerank_model_name"):
                value = str(settings.get(key, "") or "").strip()
                if value:
                    return value
        env_value = str(os.getenv("RERANKER_MODEL_NAME", "") or "").strip()
        if env_value:
            return env_value
        return DEFAULT_RERANKER_MODEL

    @staticmethod
    def create_reranker(settings):
        try:
            model_name = RerankFactory._resolve_model_name(settings)
            return LocalReranker(model_name=model_name)
        except Exception as e:
            logger.error(f"初始化重排序模型失败，已自动降级为不启用重排序: {str(e)}")
            return None

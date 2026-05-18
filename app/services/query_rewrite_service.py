import json
import re
from typing import List

from langchain_core.prompts import ChatPromptTemplate

from app.services.settings_service import settings_service
from app.utils.llm_factory import LLMFactory
from app.utils.logger import get_logger

logger = get_logger(__name__)


class QueryRewriteService:
    def __init__(self):
        self.settings = settings_service.get()
        self.rewrite_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是检索查询改写助手。请把用户问题改写成 2 到 4 个互补的检索子问题。"
                    "仅输出 JSON 数组字符串，不要输出解释。",
                ),
                (
                    "human",
                    "用户问题：{question}\n"
                    "要求：\n"
                    "1) 子问题要互补，避免重复。\n"
                    "2) 每个子问题可直接用于知识库检索。\n"
                    "3) 数量必须在 2~4 之间。\n"
                    "4) 输出格式必须是 JSON 数组，例如：[\"子问题1\", \"子问题2\"]。",
                ),
            ]
        )

    def _parse_queries(self, text: str) -> List[str]:
        if not text:
            return []
        content = text.strip()
        match = re.search(r"\[[\s\S]*\]", content)
        if match:
            content = match.group(0)
        try:
            data = json.loads(content)
        except Exception:
            return []
        if not isinstance(data, list):
            return []
        queries = []
        seen = set()
        for item in data:
            query = str(item).strip()
            if not query:
                continue
            if query in seen:
                continue
            seen.add(query)
            queries.append(query)
        return queries

    def rewrite(self, question: str, temperature: float = 0.2) -> List[str]:
        if not question or not question.strip():
            return []
        llm = LLMFactory.create_llm(self.settings, temperature=temperature, streaming=False)
        chain = self.rewrite_prompt | llm
        try:
            resp = chain.invoke({"question": question.strip()})
            content = getattr(resp, "content", "") or ""
            queries = self._parse_queries(content)
            # 限定在 2~4；不足则降级为空（由上层回退原问题）
            if 2 <= len(queries) <= 4:
                return queries
            if len(queries) > 4:
                return queries[:4]
            return []
        except Exception as e:
            logger.warning(f"查询改写失败，回退原问题: {e}")
            return []


query_rewrite_service = QueryRewriteService()

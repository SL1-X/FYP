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
                    "You are a retrieval query rewrite assistant. Rewrite the user question "
                    "into 2 to 4 complementary sub-queries for knowledge-base retrieval. "
                    "Output only a JSON array of strings, with no explanation. "
                    "Output the response strictly in English.",
                ),
                (
                    "human",
                    "User question: {question}\n"
                    "Requirements:\n"
                    "1) Sub-queries must be complementary and non-duplicative.\n"
                    "2) Each sub-query should be directly usable for KB retrieval.\n"
                    "3) The count must be between 2 and 4.\n"
                    "4) Output must be a JSON array, e.g. [\"sub-query 1\", \"sub-query 2\"].\n"
                    "Output the response strictly in English.",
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
            #  2~4;()
            if 2 <= len(queries) <= 4:
                return queries
            if len(queries) > 4:
                return queries[:4]
            return []
        except Exception as e:
            logger.warning(f"Query rewrite failed. Falling back to original question:  {e}")
            return []


query_rewrite_service = QueryRewriteService()

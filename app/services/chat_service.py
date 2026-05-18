from app.services.settings_service import (
    settings_service,
    DEFAULT_ANSWER_LAYOUT_PROMPT,
    DEFAULT_LANGUAGE_POLICY_PROMPT,
)
from app.utils.llm_factory import LLMFactory
from langchain_core.prompts import ChatPromptTemplate
from app.utils.logger import get_logger
from app.services.rag_service import rag_service

logger = get_logger(__name__)


class ChatService:
    def __init__(self):
        self.settings = settings_service.get()

    def chat_stream(self, question, history=None, temperature=None):
        # 如果传入了 temperature 参数，则使用传入的值，否则使用系统默认值
        if temperature is None:
            temperature = float(self.settings.get("llm_temperature", " 0.7"))
        temperature = max(0.0, min(temperature, 2.0))
        chat_system_prompt = self.settings.get("chat_system_prompt")
        if not chat_system_prompt:
            chat_system_prompt = (
                "You are a professional AI assistant. Please answer users' questions in a friendly and accurate manner. "
                "Use the same language as the user's question: answer in Chinese for Chinese questions, and in English for English questions."
            )
        llm = LLMFactory.create_llm(self.settings, temperature=temperature)
        if history is None:
            history = []
        # 将历史对话加入提示词，让每个会话具备上下文记忆能力
        messages = [
            ("system", chat_system_prompt),
            ("system", DEFAULT_ANSWER_LAYOUT_PROMPT),
            ("system", DEFAULT_LANGUAGE_POLICY_PROMPT),
        ]
        for message in history[-20:]:
            role = message.get("role")
            content = (message.get("content") or "").strip()
            if not content:
                continue
            if role == "assistant":
                messages.append(("ai", content))
            else:
                messages.append(("human", content))
        messages.append(("human", question))
        prompt = ChatPromptTemplate.from_messages(messages)
        chain = prompt | llm
        # 服务器准备开始向客户端发送消息
        yield {"type": "start", "content": ""}
        full_answer = ""
        try:
            # 遍历大模型生成的每一段代码
            for chunk in chain.stream({}):
                if hasattr(chunk, "content") and chunk.content:
                    content = chunk.content
                    full_answer += content
                    yield {"type": "content", "content": content}
        except Exception as e:
            logger.error(f"流式生成时出错:{e}")
            yield {"type": "error", "content": f"流式生成时出错:{e}"}
            return
        yield {"type": "done", "content": "", "metadata": {"question": question}}

    # 流式知识库问答接口
    def ask_stream(self, kb_id, question, history=None, temperature=None, retrieval_mode=None, top_k=None, vector_threshold=None, vector_weight=None, keyword_threshold=None):
        # 如果传入了配置参数，则使用传入的值，否则使用系统默认值
        if temperature is None:
            temperature = float(self.settings.get("llm_temperature", 0.7))
        temperature = max(0.0, min(temperature, 2.0))
        
        # 更新 rag_service 的配置
        return rag_service.ask_stream(
            kb_id, 
            question=question,
            history=history,
            temperature=temperature,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            vector_threshold=vector_threshold,
            vector_weight=vector_weight,
            keyword_threshold=keyword_threshold
        )


chat_service = ChatService()

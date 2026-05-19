from app.services.settings_service import (
    settings_service,
    DEFAULT_ANSWER_LAYOUT_PROMPT,
    build_default_chat_system_prompt,
    build_language_policy_prompt,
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
        self.settings = settings_service.get()
        #  temperature ,Using ,Using 
        if temperature is None:
            temperature = float(self.settings.get("llm_temperature", " 0.7"))
        temperature = max(0.0, min(temperature, 2.0))
        preferred_language = self.settings.get("language", "en")
        language_policy_prompt = build_language_policy_prompt(preferred_language)
        chat_system_prompt = self.settings.get("chat_system_prompt")
        if not chat_system_prompt:
            chat_system_prompt = build_default_chat_system_prompt(preferred_language)
        llm = LLMFactory.create_llm(self.settings, temperature=temperature)
        if history is None:
            history = []
        # ,
        messages = [
            ("system", chat_system_prompt),
            ("system", DEFAULT_ANSWER_LAYOUT_PROMPT),
            ("system", language_policy_prompt),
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
        # Send
        yield {"type": "start", "content": ""}
        full_answer = ""
        try:
            # 
            for chunk in chain.stream({}):
                if hasattr(chunk, "content") and chunk.content:
                    content = chunk.content
                    full_answer += content
                    yield {"type": "content", "content": content}
        except Exception as e:
            logger.error(f"Streaming generation error: {e}")
            yield {"type": "error", "content": f"Streaming generation error: {e}"}
            return
        yield {"type": "done", "content": "", "metadata": {"question": question}}

    # Knowledge base
    def ask_stream(
        self,
        kb_id,
        question,
        history=None,
        temperature=None,
        retrieval_mode=None,
        top_k=None,
        vector_threshold=None,
        vector_weight=None,
        keyword_threshold=None,
        chat_style="balanced",
    ):
        # ,Using ,Using 
        if temperature is None:
            temperature = float(self.settings.get("llm_temperature", 0.7))
        temperature = max(0.0, min(temperature, 2.0))
        
        #  rag_service 
        return rag_service.ask_stream(
            kb_id, 
            question=question,
            history=history,
            temperature=temperature,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            vector_threshold=vector_threshold,
            vector_weight=vector_weight,
            keyword_threshold=keyword_threshold,
            chat_style=chat_style,
        )


chat_service = ChatService()

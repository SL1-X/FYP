from app.services.base_service import BaseService
from app.models.chat_session import ChatSession
from app.models.chat_message import ChatMessage
from app.utils.llm_factory import LLMFactory
from langchain_core.prompts import ChatPromptTemplate
from app.utils.logger import get_logger
from app.services.answer_evaluator_service import answer_evaluator_service
from sqlalchemy import desc
from datetime import datetime
import json
import re

logger = get_logger(__name__)


class ChatSessionService(BaseService[ChatSession]):
    _MODE_LABEL_TO_KEY = {
        "向量检索": "vector",
        "BM25检索": "keyword",
        "混合检索": "hybrid",
    }

    def _parse_multi_mode_answers_from_content(self, content):
        answers = {"vector": "", "keyword": "", "hybrid": ""}
        if not content:
            return answers
        pattern = re.compile(
            r"###\s*(向量检索|BM25检索|混合检索)\s*\n\n([\s\S]*?)(?=\n\n###\s*(?:向量检索|BM25检索|混合检索)\s*\n\n|$)"
        )
        matched = False
        for match in pattern.finditer(content):
            matched = True
            label = (match.group(1) or "").strip()
            mode = self._MODE_LABEL_TO_KEY.get(label)
            if not mode:
                continue
            answers[mode] = (match.group(2) or "").strip()
        if not matched:
            answers["hybrid"] = content
        return answers

    def _build_multi_mode_history_payload(self, question, content, sources):
        if not question or not isinstance(sources, list) or not sources:
            return None
        mode_order = ("vector", "keyword", "hybrid")
        sources_map = {mode: [] for mode in mode_order}
        has_mode_sources = False
        for src in sources:
            mode = src.get("mode") if isinstance(src, dict) else None
            if mode in sources_map:
                sources_map[mode].append(src)
                has_mode_sources = True
        if not has_mode_sources:
            return None

        answers = self._parse_multi_mode_answers_from_content(content or "")
        evaluation_summary = answer_evaluator_service.evaluate_multi_mode_answers(
            question=question, multi_answers=answers, sources_map=sources_map
        )
        return {
            "multi_answers": answers,
            "sources_map": sources_map,
            "evaluation_summary": evaluation_summary,
            "best_mode": evaluation_summary.get("best_mode"),
        }

    def create_session(self, user_id, kb_id=None, title=None):
        with self.transaction() as session:
            if not title:
                title = "新对话"
            chat_session = ChatSession(user_id=user_id, title=title, kb_id=kb_id)
            session.add(chat_session)
            session.flush()
            session.refresh(chat_session)
            self.logger.info(f"已经创建聊天会话:{chat_session.id},用户ID:{user_id}")
            return chat_session.to_dict()

    def list_sessions(self, user_id, page=1, page_size=100):
        with self.transaction() as session:
            query = session.query(ChatSession).filter_by(user_id=user_id)
            return self.paginate_query(
                query,
                page=page,
                page_size=page_size,
                order_by=desc(ChatSession.updated_at),
            )

    def delete_session(self, session_id, user_id):
        with self.transaction() as session:
            # TODO 应该先删除会话下面的消息再删除此会话
            chat_session = (
                session.query(ChatSession)
                .filter_by(id=session_id, user_id=user_id)
                .first()
            )
            if not chat_session:
                return False
            session.delete(chat_session)
            self.logger.info(f"删除会话{session_id}成功")
            return True

    def delete_all_session(self, user_id):
        with self.transaction() as session:
            count = session.query(ChatSession).filter_by(user_id=user_id).delete()
            self.logger.info(f"已经删除了用户{user_id}的个{count}聊天会话")
            return count

    def get_messages(self, session_id, user_id):
        with self.session() as session:
            if user_id:
                chat_session = (
                    session.query(ChatSession)
                    .filter_by(id=session_id, user_id=user_id)
                    .first()
                )
                if not chat_session:
                    return []
            # 查询此对话的历史消息
            messages = (
                session.query(ChatMessage)
                .filter_by(session_id=session_id)
                .order_by(ChatMessage.created_at)
                .all()
            )
            result = [message.to_dict() for message in messages]
            last_user_question = ""
            for msg in result:
                role = msg.get("role")
                content = msg.get("content") or ""
                if role == "user":
                    last_user_question = content
                    continue
                if role != "assistant":
                    continue
                payload = self._build_multi_mode_history_payload(
                    question=last_user_question,
                    content=content,
                    sources=msg.get("sources"),
                )
                if payload:
                    msg.update(payload)
            return result

    def add_message(self, session_id, role, content, sources=None):
        with self.transaction() as session:
            # 构建新的消息对象
            sources_str = json.dumps(sources) if sources is not None else None
            message = ChatMessage(
                session_id=session_id, role=role, content=content, sources=sources_str
            )
            session.add(message)
            # 查询出当前的会话对象
            chat_session = session.query(ChatSession).filter_by(id=session_id).first()
            if chat_session:
                # 更新会话的更新时间
                chat_session.updated_at = datetime.now()
                # 如果是此消息的用户角色是用户的话,并且此对话标题为空或者是新对话,说明还没有设置标题
                if role == "user" and (
                    not chat_session.title or chat_session.title == "新对话"
                ):
                    title = content[:30] + ("..." if len(content) > 30 else "")
                    chat_session.title = title
            session.flush()
            session.refresh(message)
            return message.to_dict()

    def get_session_by_id(self, session_id, user_id):
        with self.session() as session:
            query = session.query(ChatSession).filter_by(id=session_id)
            if user_id:
                query = query.filter_by(user_id=user_id)
            chat_session = query.first()
            if chat_session:
                return chat_session.to_dict()
            else:
                return None


session_service = ChatSessionService()

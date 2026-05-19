from sqlalchemy import Column, String, DateTime, Boolean, ForeignKey
from sqlalchemy.sql import func
from sqlalchemy.orm import Mapped, mapped_column
import uuid
from app.models.base import BaseModel


class ChatSession(BaseModel):
    # user
    __tablename__ = "chat_session"
    # __repr__
    __repr_fields__ = ["id", "user_id", "title"]
    id = Column(String(32), primary_key=True, default=lambda: uuid.uuid4().hex[:32])
    # UserID,userid,DeleteUserDelete,,
    user_id = Column(
        String(32),
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # Knowledge base
    kb_id = Column(
        String(32),
        ForeignKey("knowledgebase.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    # 
    title = Column(String(128), nullable=True)
    # Created Time Current 
    created_at = Column(DateTime, default=func.now(), index=True)
    # Updated Time Current,Current
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

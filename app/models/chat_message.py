from sqlalchemy import Column, String, DateTime, Boolean, ForeignKey, Text
from sqlalchemy.sql import func
from sqlalchemy.orm import Mapped, mapped_column
import uuid
import json
from app.models.base import BaseModel


class ChatMessage(BaseModel):
    # user
    __tablename__ = "chat_message"
    # __repr__
    __repr_fields__ = ["id", "session_id", "role"]
    id = Column(String(32), primary_key=True, default=lambda: uuid.uuid4().hex[:32])
    # 
    session_id = Column(
        String(32),
        ForeignKey("chat_session.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    #  user assistant
    role = Column(String(64), nullable=True)
    # Content
    content = Column(Text, nullable=True)
    # ,JSON Using ,Knowledge basesources
    sources = Column(Text, nullable=True)
    # Created Time Current 
    created_at = Column(DateTime, default=func.now(), index=True)
    # Updated Time Current,Current
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    def to_dict(self, exclude=[], **kwargs):
        result = super().to_dict(exclude=exclude, **kwargs)
        if result.get("sources") and isinstance(result["sources"], str):
            try:
                result["sources"] = json.loads(result["sources"])
            except json.JSONDecodeError:
                result["sources"] = None
        return result

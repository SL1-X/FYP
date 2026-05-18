import uuid
from datetime import datetime
from sqlalchemy import Column, String, DateTime, Boolean, ForeignKey
from app.models.base import BaseModel


class PasswordResetToken(BaseModel):
    __tablename__ = "password_reset_token"
    __repr_fields__ = ["id", "user_id", "is_used"]

    id = Column(String(32), primary_key=True, default=lambda: uuid.uuid4().hex[:32])
    user_id = Column(String(32), ForeignKey("user.id"), nullable=False, index=True)
    token_hash = Column(String(64), nullable=False, unique=True, index=True)
    expires_at = Column(DateTime, nullable=False, index=True)
    is_used = Column(Boolean, nullable=False, default=False)
    used_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

from sqlalchemy import Column, String, DateTime, Boolean
from sqlalchemy.sql import func
from sqlalchemy.orm import Mapped, mapped_column
import uuid
from app.models.base import BaseModel


class User(BaseModel):
    # user
    __tablename__ = "user"
    # __repr__
    __repr_fields__ = ["id", "username"]
    id = Column(String(32), primary_key=True, default=lambda: uuid.uuid4().hex[:32])
    # Username
    username = Column(String(64), nullable=False, unique=True, index=True)
    # username: Mapped[str] = mapped_column(String(100), nullable=False)
    # Email
    email = Column(String(128), nullable=True, unique=True, index=True)
    # Password
    password_hash = Column(String(255), nullable=False)
    #   
    is_active = Column(Boolean, nullable=False, default=True)
    # Created Time Current 
    created_at = Column(DateTime, default=func.now(), index=True)
    # Updated Time Current,Current
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    def to_dict(self, include_password=False, **kwargs):
        exclude = ["password_hash"] if not include_password else []
        return super().to_dict(exclude=exclude, **kwargs)

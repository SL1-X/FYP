from sqlalchemy import Column, String, DateTime, Integer, Text, ForeignKey
from sqlalchemy.sql import func
from sqlalchemy.orm import Mapped, mapped_column
import uuid
from app.models.base import BaseModel


class Knowledgebase(BaseModel):
    # knowledgebase
    __tablename__ = "knowledgebase"
    # __repr__
    __repr_fields__ = ["id", "name"]
    id = Column(String(32), primary_key=True, default=lambda: uuid.uuid4().hex[:32])
    # UserID,userid,DeleteUserDelete,,
    user_id = Column(
        String(32),
        ForeignKey("user.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # Knowledge baseName
    name = Column(String(128), nullable=False, unique=True, index=True)
    # Knowledge baseDescription
    description = Column(Text, nullable=True)
    # Knowledge base ,Saveminio
    cover_image = Column(String(512), nullable=True, comment="")
    # Chunk Size
    chunk_size = Column(Integer, nullable=False, comment="Chunk Size")
    # Chunk Overlap
    chunk_overlap = Column(Integer, nullable=False, comment="Chunk Overlap")
    # Created Time Current 
    created_at = Column(DateTime, default=func.now(), index=True)
    # Updated Time Current,Current
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

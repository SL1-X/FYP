from sqlalchemy import Column, String, DateTime, Integer, Text, ForeignKey, BigInteger
from sqlalchemy.sql import func
import uuid
from app.models.base import BaseModel


class Document(BaseModel):
    # document
    __tablename__ = "document"
    # __repr__
    __repr_fields__ = ["id", "name"]
    id = Column(String(32), primary_key=True, default=lambda: uuid.uuid4().hex[:32])
    # Knowledge base
    kb_id = Column(
        String(32),
        ForeignKey("knowledgebase.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # Name
    name = Column(String(255), nullable=False)
    # 
    file_path = Column(String(512), nullable=False)
    # 
    file_type = Column(String(32), nullable=False)
    # File Size
    file_size = Column(BigInteger, nullable=False)
    # Document Status pending Pending
    status = Column(String(32), nullable=False)
    # Chunk Count
    chunk_count = Column(Integer, nullable=True)
    # 
    error_message = Column(Text, nullable=True)
    # Created Time Current 
    created_at = Column(DateTime, default=func.now(), index=True)
    # Updated Time Current,Current
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    # 
    # __table_args———— = (Index("name"), Index("kb_id"))


#   index=True,  
# unique=True 

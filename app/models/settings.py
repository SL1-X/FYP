from sqlalchemy import Column, String, DateTime, Text, Float, Integer
from sqlalchemy.sql import func
from app.models.base import BaseModel


class Settings(BaseModel):
    # settings
    __tablename__ = "settings"
    # __repr__
    __repr_fields__ = ["id"]
    id = Column(String(32), primary_key=True, default="global")
    # Model Provider
    embedding_provider = Column(
        String(64), nullable=False, default="huggingface"
    )  # huggingface  openai ollama
    # Name
    embedding_model_name = Column(String(256), nullable=False)
    # 
    embedding_base_url = Column(String(64), nullable=True)
    # 
    embedding_api_key = Column(String(64), nullable=True)

    # LLMModel Provider
    llm_provider = Column(
        String(64), nullable=False, default="deepseek"
    )  # deepseek  openai ollama
    # LLMName
    llm_model_name = Column(String(64), nullable=True)
    # LLM
    llm_base_url = Column(String(64), nullable=True)
    # LLM
    llm_api_key = Column(String(64), nullable=True)
    # LLM
    llm_temperature = Column(String(64), nullable=True, default="0.7")

    # Prompt Settings
    # Chat
    chat_system_prompt = Column(Text, nullable=True)
    # Knowledge baseChat
    rag_system_prompt = Column(Text, nullable=True)
    # Knowledge base
    rag_query_prompt = Column(Text, nullable=True)
    # (en or zh)
    language = Column(String(16), nullable=True, default="en")

    # Settings
    # Retrieval Mode  vector(Vector Retrieval) keyword() hybird(Hybrid Retrieval)
    retrieval_mode = Column(
        String(32),
        nullable=False,
        default="hybrid",
        comment=":vector(Vector Retrieval) keyword() hybird(Hybrid Retrieval)",
    )
    # Vector Threshold
    vector_threshold = Column(Float, nullable=True, default=0.05, comment="Vector Threshold")
    # 
    keyword_threshold = Column(
        Float, nullable=True, default=0.5, comment=""
    )
    # Vector Weight Hybrid Retrieval,Settings
    vector_weight = Column(
        Float,
        nullable=True,
        default=0.3,
        comment="Vector Retrieval(Hybrid RetrievalUsing )",
    )
    #  ,,10
    top_k = Column(Integer, nullable=True, default=15, comment="")
    # Agentic (0-100)
    agentic_conf_threshold = Column(
        Float, nullable=True, default=80.0, comment="Overall Score"
    )
    # Agentic (1)
    agentic_max_iters = Column(
        Integer, nullable=True, default=2, comment="-"
    )
    # Created Time Current 
    created_at = Column(DateTime, default=func.now(), index=True)
    # Updated Time Current,Current
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

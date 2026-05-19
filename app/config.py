import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


# 
class Config:
    BASE_DIR = Path(__file__).parent.parent
    # 
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
    PASSWORD_RESET_TOKEN_EXPIRE_MINUTES = int(
        os.environ.get("PASSWORD_RESET_TOKEN_EXPIRE_MINUTES", 30)
    )

    # 
    # 
    APP_HOST = os.environ.get("APP_HOST", "0.0.0.0")
    # 
    APP_PORT = os.environ.get("APP_PORT", 5001)
    # 
    APP_DEBUG = os.environ.get("APP_DEBUG", "false").lower() == "true"
    # UploadFile Size
    MAX_FILE_SIZE = int(os.environ.get("MAX_FILE_SIZE", 104857600))  # 100M
    #  Upload
    ALLOWED_EXTENSIONS = {"pdf", "docx", "xlsx", "pptx", "txt", "md", "csv"}
    #  Upload
    ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "gif", "webp"}
    #  Upload,5M
    MAX_IMAGE_SIZE = int(os.environ.get("MAX_IMAGE_SIZE", 5242880))
    # (CurrentUsing  Docling,Failed)
    DOC_PARSER_BACKEND = os.environ.get("DOC_PARSER_BACKEND", "docling")
    DOC_PARSER_FALLBACK = os.environ.get("DOC_PARSER_FALLBACK", "pdfplumber")
    PDF_SNIFF_PAGES = int(os.environ.get("PDF_SNIFF_PAGES", 2))
    PDF_SNIFF_TEXT_CHAR_THRESHOLD = int(
        os.environ.get("PDF_SNIFF_TEXT_CHAR_THRESHOLD", 100)
    )

    # 
    # 
    LOG_DIR = os.environ.get("LOG_DIR", "./logs")
    # 
    LOG_FILE = os.environ.get("LOG_FILE", "rag_lite.log")
    # 
    LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
    # 
    LOG_ENABLE_FILE = os.environ.get("LOG_ENABLE_FILE", "true").lower() == "true"
    # 
    LOG_ENABLE_CONSOLE = os.environ.get("LOG_ENABLE_CONSOLE", "true").lower() == "true"

    DB_HOST = os.environ.get("DB_HOST", "localhost")
    DB_PORT = os.environ.get("DB_PORT", 3306)
    DB_USER = os.environ.get("DB_USER", "root")
    DB_PASSWORD = os.environ.get("DB_PASSWORD", "root")
    #DB_PASSWORD = os.environ.get("DB_PASSWORD", "123456")
    DB_NAME = os.environ.get("DB_NAME", "rag_v4")
    DB_CHARSET = os.environ.get("DB_CHARSET", "utf8mb4")

    # 
    STORAGE_TYPE = os.environ.get("STORAGE_TYPE", "local")  # local / minio
    # 
    STORAGE_DIR = os.environ.get("STORAGE_DIR", "./storages")

    # MinIO ( STORAGE_TYPE='minio' Using )
    MINIO_ENDPOINT = os.environ.get("MINIO_ENDPOINT", "")
    MINIO_ACCESS_KEY = os.environ.get("MINIO_ACCESS_KEY", "")
    MINIO_SECRET_KEY = os.environ.get("MINIO_SECRET_KEY", "")
    MINIO_BUCKET_NAME = os.environ.get("MINIO_BUCKET_NAME", "rag-lite")
    MINIO_SECURE = os.environ.get("MINIO_SECURE", "false").lower() == "true"
    MINIO_REGION = os.environ.get("MINIO_REGION", None)

    DEEPSEEK_CHAT_MODEL = os.environ.get("DEEPSEEK_CHAT_MODEL", "deepseek-chat")
    DEEPSEEK_API_KEY = os.environ.get(
        "DEEPSEEK_API_KEY", "sk-28f6730a171b4880bbf1fe04c7538271"
    )
    DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    OPENAI_CHAT_MODEL = os.environ.get("DEEPSEEK_CHAT_MODEL", "deepseek-chat")
    OPENAI_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
    OPENAI_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    OLLAMA_CHAT_MODEL = os.environ.get("DEEPSEEK_CHAT_MODEL", "deepseek-chat")
    OLLAMA_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
    OLLAMA_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    # (OpenAI , Ollama)
    VISION_BASE_URL = os.environ.get("VISION_BASE_URL", "http://localhost:11434/v1")
    VISION_MODEL_NAME = os.environ.get("VISION_MODEL_NAME", "llama3.2-vision")
    VISION_API_KEY = os.environ.get("VISION_API_KEY", "ollama")
    # 
    VECTOR_DB_TYPE = os.environ.get("VECTOR_DB_TYPE", "chroma")  # chroma or milvus
    #  chroma
    CHROMA_PERSIST_DIRECTORY = os.environ.get("CHROMA_PERSIST_DIRECTORY", "./chroma_db")

    MILVUS_HOST = os.environ.get("MILVUS_HOST", "localhost")
    MILVUS_PORT = os.environ.get("MILVUS_PORT", "19530")

    # SMTP 
    SMTP_HOST = os.environ.get("SMTP_HOST", "")
    SMTP_PORT = int(os.environ.get("SMTP_PORT", 465))
    SMTP_USER = os.environ.get("SMTP_USER", "")
    SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")
    SMTP_USE_SSL = os.environ.get("SMTP_USE_SSL", "true").lower() == "true"
    SMTP_FROM_EMAIL = os.environ.get("SMTP_FROM_EMAIL", SMTP_USER)
    SMTP_FROM_NAME = os.environ.get("SMTP_FROM_NAME", "Smart RAG")

    # Query Rewrite ( A/B,)
    RAG_ENABLE_QUERY_REWRITE = (
        os.environ.get("RAG_ENABLE_QUERY_REWRITE", "false").lower() == "true"
    )
    # :child_only / child_first / mixed
    RAG_RETRIEVAL_CHUNK_POLICY = os.environ.get(
        "RAG_RETRIEVAL_CHUNK_POLICY", "child_first"
    )
    # Prepend section path in content body before embedding/indexing.
    RAG_PREPEND_SECTION_PATH = (
        os.environ.get("RAG_PREPEND_SECTION_PATH", "true").lower() == "true"
    )
    #  parent (0-1,)
    RAG_PARENT_SCORE_PENALTY = float(os.environ.get("RAG_PARENT_SCORE_PENALTY", 0.85))
    #  parent 
    RAG_CONTEXT_PARENT_TOP_N = int(os.environ.get("RAG_CONTEXT_PARENT_TOP_N", 2))

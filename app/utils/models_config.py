# Model Settings
#  Embedding  LLM 
"""
Model Settings
 Embedding  LLM 
"""

# (Embedding Models)
EMBEDDING_MODELS = {
    # HuggingFace 
    "huggingface": {
        # Name
        "name": "HuggingFace Embeddings",
        # DescriptionNotes
        "description": " HuggingFace ",
        # 
        "models": [
            # :all-MiniLM-L6-v2
            {
                # Model Name
                "name": "sentence-transformers/all-MiniLM-L6-v2",
                # 
                # "path": "C:/Users/lenovo/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2",
                "path": "C:/Users/websk/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2",
                # Vector Dimension
                "dimension": "384",
                # Description
                "description": "General-purpose embedding model with fast inference.",
            },
            # :paraphrase-multilingual-MiniLM-L12-v2
            {
                "name": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                "path": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                "dimension": "384",
                "description": "Multilingual embedding model suitable for cross-language text.",
            },
            # :bge-small-zh-v1.5
            {
                "name": "BAAI/bge-small-zh-v1.5",
                "path": "BAAI/bge-small-zh-v1.5",
                "dimension": "512",
                "description": "Chinese-focused embedding model.",
            },
        ],
        #  API Key
        "requires_api_key": True,
        #  Base URL
        "requires_base_url": True,
    },
    # OpenAI 
    "openai": {
        "name": "OpenAI Embeddings",
        "description": "OpenAI ",
        # OpenAI 
        "models": [
            {
                "name": "text-embedding-3-small",
                "dimension": "1536",
                "description": "Cost-efficient OpenAI embedding model.",
            },
            {
                "name": "text-embedding-3-large",
                "dimension": "3072",
                "description": "High-quality OpenAI embedding model.",
            },
            {
                "name": "text-embedding-ada-002",
                "dimension": "1536",
                "description": "Legacy OpenAI embedding model.",
            },
        ],
        "requires_api_key": True,
        "requires_base_url": True,
    },
    #  Ollama 
    "ollama": {
        "name": "Ollama Embeddings",
        "description": " Ollama ",
        # Ollama 
        "models": [
            {
                "name": "nomic-embed-text",
                "dimension": "768",
                "description": "Local embedding model for Ollama environments.",
            }
        ],
        "requires_api_key": False,
        "requires_base_url": True,
    },
}

#  LLM(,/)
LLM_MODELS = {
    # DeepSeek Model Settings
    "deepseek": {
        "name": "DeepSeek",
        "description": "DeepSeek API",
        # DeepSeek 
        "models": [
            # DeepSeek 
            {"name": "deepseek-chat", "description": "General-purpose DeepSeek chat model."},
            # DeepSeek 
            {"name": "deepseek-coder", "description": "DeepSeek model optimized for coding tasks."},
        ],
        "requires_api_key": True,
        "requires_base_url": True,
    },
    # OpenAI LLM Settings
    "openai": {
        "name": "OpenAI",
        "description": "OpenAI API",
        # OpenAI 
        "models": [
            {"name": "gpt-4", "description": "High-quality GPT-4 model."},
            {"name": "gpt-4-turbo", "description": "Fast GPT-4 Turbo variant."},
            {"name": "gpt-3.5-turbo", "description": "Cost-efficient GPT-3.5 Turbo model."},
        ],
        "requires_api_key": True,
        "requires_base_url": False,
    },
    #  Ollama LLM Settings
    "ollama": {
        "name": "Ollama",
        "description": " Ollama ",
        # Ollama 
        "models": [
            {"name": "llama2", "description": "Llama 2 model for local inference."},
            {"name": "mistral", "description": "Mistral model for local inference."},
            {"name": "qwen", "description": "Qwen model for local inference."},
        ],
        "requires_api_key": False,
        "requires_base_url": True,
    },
}

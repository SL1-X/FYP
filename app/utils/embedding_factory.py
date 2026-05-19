from app.services.settings_service import settings_service
from app.utils.logger import get_logger
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings

logger = get_logger(__name__)


class EmbeddingFactory:
    @staticmethod
    def create_embeddings():
        settings = settings_service.get()
        embedding_provider = settings.get("embedding_provider")
        embedding_model_name = settings.get("embedding_model_name")
        embedding_api_key = settings.get("embedding_api_key")
        embedding_base_url = settings.get("embedding_base_url")
        try:
            if embedding_provider == "huggingface":
                embeddings = HuggingFaceEmbeddings(  #  
                    model_name=embedding_model_name,  # baseurl,apikey
                    model_kwargs={"device": "cpu"},
                    # normalize_embeddings,1,
                    encode_kwargs={"normalize_embeddings": True},
                )
                logger.info(f"HuggingFaceEmbeddings:{embedding_model_name}")
            elif (
                embedding_provider == "openai"
            ):  # ,OPENAI
                embeddings = OpenAIEmbeddings(  # baseUrl,apikey
                    model_name=embedding_model_name, openai_api_key=embedding_api_key
                )
                logger.info(f"OpenAIEmbeddings:{embedding_model_name}")
            elif (
                embedding_provider == "ollama"
            ):  #  baseURL,apikey
                embeddings = OllamaEmbeddings(
                    model_name=embedding_model_name, base_url=embedding_base_url
                )
                logger.info(f"HuggingFaceEmbeddings:{embedding_model_name}")
            else:
                logger.warning(f"Unknown embedding provider. Fallback to huggingface.")
                embeddings = HuggingFaceEmbeddings(
                    model_name=embedding_model_name,
                    model_kwargs={"device": "cpu"},
                    # normalize_embeddings,1,
                    encode_kwargs={"normalize_embeddings": True},
                )
            return embeddings
        except Exception as e:
            logger.info(f"Failed:{e}", exc_info=True)
            return HuggingFaceEmbeddings(
                model_name=embedding_model_name,
                model_kwargs={"device": "cpu"},
                # normalize_embeddings,1,
                encode_kwargs={"normalize_embeddings": True},
            )

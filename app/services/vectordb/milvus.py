from app.services.vectordb.base import VectorDBInterface
from app.config import Config
from app.utils.logger import get_logger
from app.utils.embedding_factory import EmbeddingFactory
from app.services.bm25_cache_service import bm25_cache_service
from langchain_milvus import Milvus

logger = get_logger(__name__)


class MilvusVectorDB(VectorDBInterface):
    def __init__(
        self,
    ):
        self.connection_args = {"host": Config.MILVUS_HOST, "port": Config.MILVUS_PORT}
        self.embeddings = EmbeddingFactory.create_embeddings()
        logger.info("Milvus initialized with connection args: %s", self.connection_args)

    def get_or_create_collection(self, collection_name):
        # or
        vectorstore = Milvus(
            collection_name=collection_name,  # Name
            embedding_function=self.embeddings,  # 
            connection_args=self.connection_args,  # 
        )
        # vectorstore.similarity_search
        # vectorstore.similarity_search_with_score
        # _collection,
        if hasattr(vectorstore, "_collection"):
            try:
                vectorstore._collection.load()
                logger.info("Loaded Milvus collection %s", collection_name)
            except Exception as e:
                logger.info("Milvus load skipped for %s: %s", collection_name, e)
        return vectorstore

    def add_documents(self, collection_name, documents, ids):
        vectorstore = self.get_or_create_collection(collection_name)
        if ids:
            result_ids = vectorstore.add_documents(documents=documents, ids=ids)
        else:
            result_ids = vectorstore.add_documents(documents=documents)
        if hasattr(vectorstore, "_collection"):
            # 
            vectorstore._collection.flush()
        bm25_cache_service.invalidate(collection_name)
        logger.info("Added %s documents into Milvus collection %s", len(documents), collection_name)
        return result_ids

    def delete_documents(self, collection_name, ids=None, filter=None):
        vectorstore = self.get_or_create_collection(collection_name)
        if ids:
            vectorstore.delete(ids=ids)
        elif filter:
            expr = f'doc_id=="{filter["doc_id"]}"'
            vectorstore.delete(expr=expr)
        else:
            raise ValueError(f"Neither ids nor filter was provided")
        if hasattr(vectorstore, "_collection"):
            # 
            vectorstore._collection.flush()
        bm25_cache_service.invalidate(collection_name)
        logger.info("Deleted vectors from Milvus collection %s", collection_name)

    def similarity_search_with_score(self, collection_name, query, k, filter):
        vectorstore = self.get_or_create_collection(collection_name)
        if hasattr(vectorstore, "_collection"):
            try:
                vectorstore._collection.load()
                logger.info("Loaded Milvus collection %s", collection_name)
            except Exception as e:
                logger.info("Milvus load skipped for %s: %s", collection_name, e)
        if filter:
            expr = f'doc_id=="{filter["doc_id"]}"'
            results = vectorstore.similarity_search_with_score(
                query=query, k=k, expr=expr
            )
            logger.debug("Milvus filter query returned %s results", len(results))
        else:
            results = vectorstore.similarity_search_with_score(query=query, k=k)
        return results

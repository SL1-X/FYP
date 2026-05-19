from app.services.vectordb.base import VectorDBInterface
from app.config import Config
from app.utils.logger import get_logger
from app.utils.embedding_factory import EmbeddingFactory
from app.services.bm25_cache_service import bm25_cache_service
from langchain_chroma import Chroma
import chromadb

logger = get_logger(__name__)


class ChromaVectorDB(VectorDBInterface):
    def __init__(
        self,
    ):
        self.persist_directory = Config.CHROMA_PERSIST_DIRECTORY
        self.embeddings = EmbeddingFactory.create_embeddings()
        logger.info("ChromaDB initialized at %s", self.persist_directory)

    def get_or_create_collection(self, collection_name):
        # or
        vectorstore = Chroma(
            collection_name=collection_name,  # Name
            embedding_function=self.embeddings,  # 
            persist_directory=self.persist_directory,  # 
            collection_metadata={"hnsw:space": "cosine"},
        )
        return vectorstore

    def add_documents(self, collection_name, documents, ids):
        vectorstore = self.get_or_create_collection(collection_name)
        if ids:
            result_ids = vectorstore.add_documents(documents=documents, ids=ids)
        else:
            result_ids = vectorstore.add_documents(documents=documents)
        bm25_cache_service.invalidate(collection_name)
        logger.info(f"ChromDB{collection_name}{len(documents)}documents")
        return result_ids

    def delete_documents(self, collection_name, ids=None, filter=None):
        vectorstore = self.get_or_create_collection(collection_name)
        if ids:
            vectorstore.delete(ids=ids)
        elif filter:
            # ChromaDB Using  filter Delete
            #  IDs,Delete
            try:
                # 1:  vectorstore  _collection 
                if hasattr(vectorstore, "_collection"):
                    collection = vectorstore._collection
                    # Using  where 
                    # filter : {"doc_id": "xxx"}
                    where = filter
                    results = collection.get(where=where)
                    if results and "ids" in results and results["ids"]:
                        matched_ids = results["ids"]
                        vectorstore.delete(ids=matched_ids)
                        logger.info("Deleted %s documents by filter", len(matched_ids))
                    else:
                        logger.info("No documents matched the filter")
                else:
                    # 2: Using  ChromaDB 
                    client = chromadb.PersistentClient(path=self.persist_directory)
                    try:
                        collection = client.get_collection(name=collection_name)
                        # Using  where 
                        where = filter
                        results = collection.get(where=where)
                        if results and "ids" in results and results["ids"]:
                            matched_ids = results["ids"]
                            vectorstore.delete(ids=matched_ids)
                            logger.info("Deleted %s documents by filter", len(matched_ids))
                        else:
                            logger.info("No documents matched the filter")
                    except Exception as client_error:
                        logger.warning("Failed to run filtered delete via Chroma client: %s", client_error)
                        # ,NotesDelete
                        logger.info("No documents deleted for collection %s", collection_name)
            except Exception as e:
                logger.error(f"Using filterDelete: {e}", exc_info=True)
                raise
        else:
            raise ValueError(f"Neither ids nor filter was provided")
        bm25_cache_service.invalidate(collection_name)
        logger.info("Deleted vectors for collection %s", collection_name)

    def similarity_search_with_score(self, collection_name, query, k, filter):
        vectorstore = self.get_or_create_collection(collection_name)
        if filter:
            results = vectorstore.similarity_search_with_score(
                query=query, k=k, filter=filter
            )
        else:
            results = vectorstore.similarity_search_with_score(query=query, k=k)
        return results

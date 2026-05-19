from abc import ABC, abstractmethod
from langchain_core.documents import Document


class VectorDBInterface(ABC):
    @abstractmethod
    def get_or_create_collection(self, collection_name):
        """
         or

        :param collection_name: Name
        """
        pass

    @abstractmethod
    def add_documents(self, collection_name, documents, ids):
        """
         

        :param collection_name: Name
        """
        pass

    @abstractmethod
    def delete_documents(self, collection_name, ids=None, filter=None):
        """
         or

        :param collection_name: Name
        """
        pass

    @abstractmethod
    def similarity_search_with_score(self, collection_name, query, k, filter):
        pass


# servicepackage,

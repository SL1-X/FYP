"""

"""

from abc import ABC, abstractmethod
from typing import Optional


class StorageInterface(ABC):
    @abstractmethod
    def upload_file(self, file_path, file_data):
        """
        Upload

        :param file_path:  
        :param file_data: (bytes)
        :param content_type: Content

        return: 
        """

        pass

    @abstractmethod
    def download_file(self, file_path):
        """
        

        :param file_path:  

        return: bytes
        """
        pass

    @abstractmethod
    def delete_file(self, file_path):
        """
        Delete

        :param file_path:  
        """
        pass

    @abstractmethod
    def file_exists(self, file_path):
        """
        

        :param file_path:  
        """
        pass

    @abstractmethod
    def get_file_url(self, file_path):
        """
        URL

        :param file_path:  
        Return URL
        """
        pass

from app.services.storage.base import StorageInterface
from app.config import Config
import os
from pathlib import Path
from app.utils.logger import get_logger

logger = get_logger(__name__)


class LocalStorage(StorageInterface):
    def __init__(self):
        storage_dir = Config.STORAGE_DIR
        # storage_dir
        if os.path.isabs(storage_dir):
            self.storage_dir = Path(storage_dir)
        else:
            base_dir = Path(__file__).parent.parent.parent.parent
            self.storage_dir = base_dir / storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Local storage initialized at %s", self.storage_dir)

    def _get_full_path(self, file_path):
        return self.storage_dir / file_path

    def upload_file(self, file_path, file_data):
        full_path = self._get_full_path(file_path)
        # 
        full_path.parent.mkdir(parents=True, exist_ok=True)
        # Content
        with open(full_path, "wb") as f:
            f.write(file_data)
        logger.info(f"Upload:{file_path}")
        return file_path

    def download_file(self, file_path):
        """
        

        :param file_path:  

        return: bytes
        """
        try:
            full_path = self._get_full_path(file_path)
            with open(full_path, "rb") as f:
                data = f.read()
            logger.info("Downloaded file from %s", full_path)
            return data
        except Exception as e:
            logger.error("Failed to download file: %s", e)
            raise

    def delete_file(self, file_path):
        """
        Delete

        :param file_path:  
        """
        try:
            full_path = self._get_full_path(file_path)
            if full_path.exists():
                full_path.unlink()
            logger.info(f"Delete:{full_path}")
            try:
                # Delete,CurrentDelete,Delete, DeleteFailed
                full_path.parent.rmdir()
            except OSError:
                pass
        except Exception as e:
            logger.error("Failed to delete file: %s", e)
            raise

    def file_exists(self, file_path):
        """
        

        :param file_path:  
        """
        pass

    def get_file_url(self, file_path):
        """
        URL

        :param file_path:  
        Return URL
        """
        pass

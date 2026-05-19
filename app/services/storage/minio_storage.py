from app.services.storage.base import StorageInterface
from app.config import Config
import os
from pathlib import Path
from app.utils.logger import get_logger
from minio import Minio
from minio.error import S3Error
from io import BytesIO

logger = get_logger(__name__)


class MinIOStorage(StorageInterface):
    def __init__(self):
        endpoint = getattr(Config, "MINIO_ENDPOINT", "")
        access_key = getattr(Config, "MINIO_ACCESS_KEY", "")
        secret_key = getattr(Config, "MINIO_SECRET_KEY", "")
        bucket_name = getattr(Config, "MINIO_BUCKET_NAME", "")
        secure = getattr(Config, "MINIO_SECURE", "")
        region = getattr(Config, "MINIO_REGION", "")
        self.client = Minio(
            endpoint,
            access_key=access_key,  #  Username
            secret_key=secret_key,  #  Password
            secure=secure,  # HTTPS
            region=region,  #  
        )
        self.bucket_name = bucket_name
        # ,
        if not self.client.bucket_exists(bucket_name):
            self.client.make_bucket(bucket_name)
            logger.info(f":{bucket_name}")

    def _get_full_path(self, file_path):
        return self.storage_dir / file_path

    def upload_file(self, file_path, file_data):
        try:
            data_stream = BytesIO(file_data)
            self.client.put_object(
                self.bucket_name, file_path, data_stream, length=len(file_data)
            )
            logger.info(f"Uploadmino{file_path}")
        except S3Error as e:
            logger.error(f"Uploadminio:{e}")
            raise
        except Exception as e:
            logger.error(f"Uploadminio:{e}")
            raise

    def download_file(self, file_path):
        """
        

        :param file_path:  

        return: bytes
        """
        try:
            # 
            response = self.client.get_object(self.bucket_name, file_path)
            # 
            data = response.read()
            # 
            response.close()
            # 
            response.release_conn()
            logger.info(f"mino{file_path}")
            return data
        except Exception as e:
            logger.error(f":{e}")
            raise

    def delete_file(self, file_path):
        """
        Delete

        :param file_path:  
        """
        try:
            self.client.remove_object(self.bucket_name, file_path)
            logger.info(f"minoDelete{file_path}")
        except Exception as e:
            logger.error(f":{e}")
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

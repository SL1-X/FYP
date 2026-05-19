import logging
import sys

# 
from logging.handlers import RotatingFileHandler

from pathlib import Path
from typing import Optional
from app.config import Config


class LoggerManager:
    """"""

    # 
    FORMAT_STRING = (
        "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
    )
    #  File Size 10M
    MAX_BYTES = 10 * 1024 * 1024
    # 
    BACKUP_COUNT = 5

    def __init__(self):
        self.log_dir = Path(Config.LOG_DIR)
        self.log_file = Path(Config.LOG_FILE)
        self.level = getattr(logging, Config.LOG_LEVEL.upper(), logging.INFO)
        self.enable_file = Config.LOG_ENABLE_FILE
        self.enable_console = Config.LOG_ENABLE_CONSOLE
        self._initialize()

    def _initialize(self):
        # 
        root_logger = logging.getLogger()
        # ,
        root_logger.handlers.clear()
        # Settings
        root_logger.setLevel(self.level)
        # 
        formatter = logging.Formatter(self.FORMAT_STRING)
        # 
        if self.enable_console:
            #  sys.stdout
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.level)
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)
        # 
        if self.enable_file:
            # mkdir,parents=True,,exist_ok,
            Path(self.log_dir).mkdir(parents=True, exist_ok=True)
            #  1. 2.Actions \ /
            log_path = self.log_dir / self.log_file
            #  sys.stdout
            file_handler = RotatingFileHandler(
                str(log_path),  # 
                maxBytes=self.MAX_BYTES,  # File Size
                backupCount=self.BACKUP_COUNT,  # 
                encoding="utf-8",  # 
            )
            file_handler.setLevel(self.level)
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        # warning
        logging.captureWarnings(True)

    def get_logger(self, name):
        if name is None:
            return logging.getLogger()
        # Name
        return logging.getLogger(name)


loggerManager = LoggerManager()


def get_logger(name):
    return loggerManager.get_logger(name)

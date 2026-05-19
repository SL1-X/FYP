import hashlib
import pickle
import threading
from pathlib import Path
from typing import Any

from app.config import Config
from app.utils.logger import get_logger


logger = get_logger(__name__)


class BM25CacheService:
    CACHE_VERSION = 1

    def __init__(self):
        self._memory_cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self.cache_dir = Path(Config.BASE_DIR) / "cache" / "bm25"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_file(self, collection_name: str) -> Path:
        digest = hashlib.sha256(collection_name.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.pkl"

    def get(self, collection_name: str):
        with self._lock:
            payload = self._memory_cache.get(collection_name)
            if payload:
                return payload
            cache_file = self._cache_file(collection_name)
            if not cache_file.exists():
                return None
            try:
                with cache_file.open("rb") as f:
                    payload = pickle.load(f)
                if (
                    not isinstance(payload, dict)
                    or payload.get("version") != self.CACHE_VERSION
                ):
                    self.invalidate(collection_name)
                    return None
                self._memory_cache[collection_name] = payload
                return payload
            except Exception as e:
                logger.warning(f"Failed to read BM25 cache, rebuilding. collection={collection_name}, err={e}")
                self.invalidate(collection_name)
                return None

    def set(self, collection_name: str, payload: dict[str, Any]):
        cache_payload = {"version": self.CACHE_VERSION, **payload}
        cache_file = self._cache_file(collection_name)
        temp_file = cache_file.with_suffix(".tmp")
        with self._lock:
            self._memory_cache[collection_name] = cache_payload
            try:
                with temp_file.open("wb") as f:
                    pickle.dump(cache_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
                temp_file.replace(cache_file)
            except Exception as e:
                logger.warning(f"Failed to write BM25 cache, using memory cache only. collection={collection_name}, err={e}")
                if temp_file.exists():
                    try:
                        temp_file.unlink()
                    except Exception:
                        pass

    def invalidate(self, collection_name: str):
        with self._lock:
            self._memory_cache.pop(collection_name, None)
            cache_file = self._cache_file(collection_name)
            if cache_file.exists():
                try:
                    cache_file.unlink()
                except Exception as e:
                    logger.warning(f"Failed to delete BM25 cache file. collection={collection_name}, err={e}")


bm25_cache_service = BM25CacheService()

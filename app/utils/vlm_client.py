from __future__ import annotations

import base64
import io
import random
import time
from typing import Any

from app.config import Config
from app.utils.logger import get_logger

logger = get_logger(__name__)


def is_informative_image(pil_img) -> bool:
    """Lightweight filter to skip tiny/decorative images before VLM calls."""
    if pil_img is None:
        return False
    width, height = getattr(pil_img, "size", (0, 0))
    if width <= 0 or height <= 0:
        return False
    if width < 150 and height < 150:
        return False
    ratio = float(width) / float(height)
    if ratio > 10.0 or ratio < 0.1:
        return False
    return True


def is_valid_chart(pil_img) -> bool:
    """Backward-compatible alias."""
    return is_informative_image(pil_img)


class VLMClient:
    DEFAULT_PROMPT = (
        "Describe this image concisely for RAG retrieval. "
        "Focus on chart type, key entities, visible labels, and key trends/facts. "
        "Output the response strictly in English."
    )

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
    ):
        self.base_url = base_url or Config.VISION_BASE_URL
        self.api_key = api_key or Config.VISION_API_KEY
        self.model_name = model_name or Config.VISION_MODEL_NAME
        self._client = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI

        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self._client

    def _to_data_url(self, pil_img) -> str:
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"

    def _extract_text(self, response: Any) -> str:
        text = ""
        choices = getattr(response, "choices", None) or []
        if choices:
            message = getattr(choices[0], "message", None)
            content = getattr(message, "content", "")
            if isinstance(content, str):
                text = content.strip()
            elif isinstance(content, list):
                pieces = []
                for item in content:
                    if isinstance(item, dict):
                        part = str(item.get("text", "")).strip()
                    else:
                        part = str(getattr(item, "text", "")).strip()
                    if part:
                        pieces.append(part)
                text = "\n".join(pieces).strip()
        return text

    def _is_retryable_error(self, exc: Exception) -> bool:
        try:
            from openai import APIConnectionError, APITimeoutError, APIStatusError, RateLimitError
        except Exception:
            APIConnectionError = APITimeoutError = APIStatusError = RateLimitError = tuple()  # type: ignore

        if isinstance(exc, (TimeoutError, ConnectionError)):
            return True
        if APIConnectionError and isinstance(exc, APIConnectionError):
            return True
        if APITimeoutError and isinstance(exc, APITimeoutError):
            return True
        if RateLimitError and isinstance(exc, RateLimitError):
            return True
        if APIStatusError and isinstance(exc, APIStatusError):
            status_code = int(getattr(exc, "status_code", 0) or 0)
            return status_code == 429 or status_code >= 500
        return False

    def describe_image(
        self,
        pil_img,
        *,
        prompt: str | None = None,
        max_retries: int = 2,
        request_timeout_seconds: float | None = None,
    ) -> str:
        if pil_img is None:
            raise ValueError("pil_img cannot be empty")
        request_prompt = (prompt or self.DEFAULT_PROMPT).strip()
        data_url = self._to_data_url(pil_img)
        client = self._ensure_client()

        last_error: Exception | None = None
        total_attempts = max(0, int(max_retries)) + 1
        for attempt in range(1, total_attempts + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model_name,
                    temperature=0,
                    timeout=request_timeout_seconds,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": request_prompt},
                                {"type": "image_url", "image_url": {"url": data_url}},
                            ],
                        }
                    ],
                )
                text = self._extract_text(response)
                if text:
                    return text
                raise RuntimeError("Vision model returned an empty description")
            except Exception as exc:
                last_error = exc
                if attempt >= total_attempts or not self._is_retryable_error(exc):
                    raise
                delay = (0.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.2)
                logger.warning(
                    "VLM call failed, retrying (%s/%s): %s",
                    attempt,
                    total_attempts,
                    exc,
                )
                time.sleep(delay)
        raise RuntimeError(f"Vision model call failed:  {last_error}")

    def safe_describe_image(
        self,
        pil_img,
        *,
        prompt: str | None = None,
        max_retries: int = 2,
        request_timeout_seconds: float | None = None,
    ) -> str | None:
        try:
            return self.describe_image(
                pil_img,
                prompt=prompt,
                max_retries=max_retries,
                request_timeout_seconds=request_timeout_seconds,
            )
        except Exception as exc:
            logger.warning("Vision model final failure, skipping this image:  %s", exc)
            return None


vlm_client = VLMClient()

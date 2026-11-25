import json
import logging
from typing import Any

import httpx

from core.config import get_settings
from core.exceptions import LLMUnavailableError

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.provider = settings.llm_provider
        self.api_key = settings.llm_api_key
        self.model = settings.llm_model
        self.base_url = settings.llm_base_url or "https://api.openai.com/v1"

    @property
    def fallback_active(self) -> bool:
        return not bool(self.api_key)

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        if not self.api_key:
            logger.warning("LLM API key missing: using disclosed deterministic fallback")
            raise LLMUnavailableError("Hosted LLM unavailable because no API key is configured")

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        try:
            response = httpx.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, json.JSONDecodeError) as exc:
            raise LLMUnavailableError("Hosted LLM request failed") from exc

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        text = self.generate(system_prompt, user_prompt)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                raise LLMUnavailableError("LLM did not return valid JSON")
            parsed = json.loads(text[start:end + 1])
        if not isinstance(parsed, dict):
            raise LLMUnavailableError("LLM JSON result was not an object")
        return parsed


import os
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Any

from pydantic_settings import BaseSettings, SettingsConfigDict


def apply_streamlit_secrets(secrets: Mapping[str, Any]) -> None:
    setting_names = (
        "LLM_PROVIDER",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "WEATHER_API_KEY",
        "FORGEAI_DB_PATH",
        "FORGEAI_DATA_DIR",
        "FORGEAI_EMBEDDING_MODEL",
    )
    for name in setting_names:
        if name in secrets:
            os.environ.setdefault(name, str(secrets[name]))


class Settings(BaseSettings):
    llm_provider: str = "openai"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = ""
    weather_api_key: str = ""
    forgeai_db_path: str = "forgeai.db"
    forgeai_data_dir: str = "data"
    forgeai_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def data_dir(self) -> Path:
        path = Path(self.forgeai_data_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()


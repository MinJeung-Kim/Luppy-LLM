from pydantic_settings import BaseSettings
from pydantic import Field
import os
from pathlib import Path
from dotenv import load_dotenv

# .env 파일 명시적으로 로드
env_file = Path(__file__).parent.parent.parent / ".env"
load_dotenv(env_file)


class Settings(BaseSettings):
    unsplash_key: str = Field(
        default_factory=lambda: os.getenv("UNSPLASH_ACCESS_KEY", "")
    )
    unsplash_per_page: int = Field(
        default_factory=lambda: int(os.getenv("UNSPLASH_PER_PAGE", "4"))
    )
    model_backend: str = Field(
        default_factory=lambda: os.getenv("MODEL_BACKEND", "ollama")
    )
    ollama_model: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1")
    )
    llm_model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "llama3.1"))
    llm_temperature: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )
    request_timeout: float = Field(
        default_factory=lambda: float(os.getenv("REQUEST_TIMEOUT", "8.0"))
    )

    class Config:
        extra = "ignore"


settings = Settings()

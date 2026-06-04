"""Конфигурация приложения.

Все значения читаются из переменных окружения (.env). Дефолты подобраны так,
чтобы бот запускался с любым OpenAI-совместимым провайдером (OpenAI, Groq,
OpenRouter, локальный сервер и т.д.) — достаточно поменять base_url и модель.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _get(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass
class Settings:
    # --- Telegram ---
    telegram_token: str = field(default_factory=lambda: _get("TELEGRAM_BOT_TOKEN"))

    # --- LLM (OpenAI-совместимый API) ---
    llm_api_key: str = field(default_factory=lambda: _get("LLM_API_KEY"))
    llm_base_url: str = field(default_factory=lambda: _get("LLM_BASE_URL", "https://api.openai.com/v1"))
    llm_model: str = field(default_factory=lambda: _get("LLM_MODEL", "gpt-4o-mini"))
    llm_temperature: float = field(default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.2))
    llm_max_tokens: int = field(default_factory=lambda: _get_int("LLM_MAX_TOKENS", 600))

    # --- Эмбеддинги (для семантического поиска) ---
    # Если ключ/модель недоступны — ретривер автоматически откатится на лексический поиск.
    embedding_model: str = field(default_factory=lambda: _get("EMBEDDING_MODEL", "text-embedding-3-small"))
    use_embeddings: bool = field(default_factory=lambda: _get("USE_EMBEDDINGS", "true").lower() == "true")

    # --- RAG ---
    kb_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "company_kb.md")
    top_k: int = field(default_factory=lambda: _get_int("RAG_TOP_K", 4))

    # --- Диалог ---
    max_history_turns: int = field(default_factory=lambda: _get_int("MAX_HISTORY_TURNS", 6))
    max_input_chars: int = field(default_factory=lambda: _get_int("MAX_INPUT_CHARS", 1000))

    company_name: str = field(default_factory=lambda: _get("COMPANY_NAME", "Центр Красок #1"))

    def validate(self) -> None:
        missing = []
        if not self.telegram_token:
            missing.append("TELEGRAM_BOT_TOKEN")
        if not self.llm_api_key:
            missing.append("LLM_API_KEY")
        if missing:
            raise RuntimeError(
                "Не заданы обязательные переменные окружения: "
                + ", ".join(missing)
                + ". Скопируйте .env.example в .env и заполните значения."
            )


settings = Settings()

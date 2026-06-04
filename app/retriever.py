"""Ретривер для RAG.

Стратегия:
  1. Если доступны эмбеддинги — семантический поиск по косинусной близости.
     Эмбеддинги чанков кэшируются на диск (data/.emb_cache.json), чтобы не
     пересчитывать их при каждом запуске.
  2. Если эмбеддинги недоступны (нет ключа, провайдер без /embeddings, ошибка
     сети) — автоматический откат на лёгкий лексический поиск (без внешних
     зависимостей), который для небольшой базы знаний работает вполне достойно.

Для маленькой статической базы это надёжно: бот не упадёт из-за эмбеддингов и
всегда найдёт релевантный раздел.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path

from .config import settings
from .knowledge import Chunk, load_chunks

log = logging.getLogger(__name__)

_CACHE_PATH = settings.kb_path.parent / ".emb_cache.json"
_WORD_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _kb_hash(chunks: list[Chunk], model: str) -> str:
    h = hashlib.sha256(model.encode("utf-8"))
    for c in chunks:
        h.update(c.content.encode("utf-8"))
    return h.hexdigest()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class Retriever:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = load_chunks(settings.kb_path)
        self.mode: str = "lexical"
        self._embeddings: list[list[float]] | None = None
        self._client = None

        if settings.use_embeddings and settings.llm_api_key:
            try:
                self._init_embeddings()
                self.mode = "embeddings"
                log.info("Retriever: режим эмбеддингов (%d чанков)", len(self.chunks))
            except Exception as exc:  # noqa: BLE001
                log.warning("Эмбеддинги недоступны (%s). Откат на лексический поиск.", exc)
                self.mode = "lexical"
        else:
            log.info("Retriever: лексический режим (%d чанков)", len(self.chunks))

    # ---------- эмбеддинги ----------
    def _init_embeddings(self) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        kb_hash = _kb_hash(self.chunks, settings.embedding_model)

        cached = self._load_cache(kb_hash)
        if cached is not None:
            self._embeddings = cached
            return

        resp = self._client.embeddings.create(
            model=settings.embedding_model,
            input=[c.content for c in self.chunks],
        )
        self._embeddings = [d.embedding for d in resp.data]
        self._save_cache(kb_hash)

    def _load_cache(self, kb_hash: str) -> list[list[float]] | None:
        if not _CACHE_PATH.exists():
            return None
        try:
            data = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
            if data.get("hash") == kb_hash:
                return data["embeddings"]
        except Exception:  # noqa: BLE001
            return None
        return None

    def _save_cache(self, kb_hash: str) -> None:
        try:
            _CACHE_PATH.write_text(
                json.dumps({"hash": kb_hash, "embeddings": self._embeddings}),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Не удалось сохранить кэш эмбеддингов: %s", exc)

    def _embed_query(self, query: str) -> list[float]:
        resp = self._client.embeddings.create(model=settings.embedding_model, input=[query])
        return resp.data[0].embedding

    # ---------- лексический поиск ----------
    def _lexical_scores(self, query: str) -> list[float]:
        q_tokens = set(_tokenize(query))
        scores = []
        for c in self.chunks:
            c_tokens = _tokenize(c.content)
            if not c_tokens:
                scores.append(0.0)
                continue
            c_set = set(c_tokens)
            overlap = len(q_tokens & c_set)
            # нормируем на длину запроса, чтобы не штрафовать короткие вопросы
            score = overlap / (len(q_tokens) + 1e-9)
            scores.append(score)
        return scores

    # ---------- публичный API ----------
    def retrieve(self, query: str, top_k: int | None = None) -> list[Chunk]:
        top_k = top_k or settings.top_k

        if self.mode == "embeddings" and self._embeddings is not None:
            try:
                q_emb = self._embed_query(query)
                scored = [
                    (_cosine(q_emb, emb), c)
                    for emb, c in zip(self._embeddings, self.chunks)
                ]
            except Exception as exc:  # noqa: BLE001
                log.warning("Ошибка эмбеддинга запроса (%s). Лексический фолбэк.", exc)
                scored = list(zip(self._lexical_scores(query), self.chunks))
        else:
            scored = list(zip(self._lexical_scores(query), self.chunks))

        scored.sort(key=lambda x: x[0], reverse=True)
        selected = [c for score, c in scored[:top_k] if score > 0]

        # Если ничего не нашли (короткий/нестандартный запрос) — отдаём топ-k всё равно,
        # чтобы у модели был контекст, а она уже решит, есть ли там ответ.
        if not selected:
            selected = [c for _, c in scored[:top_k]]
        return selected

    def build_context(self, query: str, top_k: int | None = None) -> str:
        chunks = self.retrieve(query, top_k)
        return "\n\n".join(c.content for c in chunks)

"""Контекст диалога: храним последние реплики по каждому пользователю.

Хранилище in-memory (dict). Для MVP этого достаточно. Для продакшена легко
заменить на Redis — интерфейс (get_history / append / reset) останется тем же.
"""
from __future__ import annotations

from collections import defaultdict, deque

from .config import settings


class DialogStore:
    def __init__(self, max_turns: int | None = None) -> None:
        # один "turn" = пара (вопрос пользователя, ответ бота) => 2 сообщения
        self._max_messages = (max_turns or settings.max_history_turns) * 2
        self._store: dict[int, deque] = defaultdict(lambda: deque(maxlen=self._max_messages))

    def get_history(self, user_id: int) -> list[dict]:
        return list(self._store[user_id])

    def append_user(self, user_id: int, text: str) -> None:
        self._store[user_id].append({"role": "user", "content": text})

    def append_assistant(self, user_id: int, text: str) -> None:
        self._store[user_id].append({"role": "assistant", "content": text})

    def reset(self, user_id: int) -> None:
        self._store.pop(user_id, None)


dialog_store = DialogStore()

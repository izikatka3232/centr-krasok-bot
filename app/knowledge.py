"""Загрузка и разбиение базы знаний на смысловые чанки.

База знаний — это markdown-файл, структурированный по разделам (## Заголовок).
Мы режем KB по этим разделам: каждый раздел = один самодостаточный чанк. Для
небольшой статической базы это даёт чистые, осмысленные фрагменты без разрывов
посреди мысли.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    title: str
    text: str

    @property
    def content(self) -> str:
        return f"## {self.title}\n{self.text}".strip()


def load_chunks(kb_path: Path) -> list[Chunk]:
    raw = Path(kb_path).read_text(encoding="utf-8")

    # Убираем вводный блок-цитату (> ...), он не нужен модели.
    lines = [ln for ln in raw.splitlines() if not ln.lstrip().startswith(">")]
    text = "\n".join(lines)

    # Режем по заголовкам уровня ## (разделы KB).
    parts = re.split(r"^##\s+", text, flags=re.MULTILINE)
    chunks: list[Chunk] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        head, _, body = part.partition("\n")
        title = head.strip()
        body = body.strip()
        # Пропускаем заголовок самого документа (# База знаний...) и пустые блоки.
        if not body or title.startswith("#"):
            continue
        chunks.append(Chunk(title=title, text=body))

    if not chunks:
        # Фолбэк: вся база одним чанком.
        chunks = [Chunk(title="Компания", text=text.strip())]
    return chunks


def full_text(kb_path: Path) -> str:
    """Вся база знаний целиком (используется как фолбэк-контекст)."""
    chunks = load_chunks(kb_path)
    return "\n\n".join(c.content for c in chunks)

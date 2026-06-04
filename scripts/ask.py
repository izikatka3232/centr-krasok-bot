"""Локальная проверка ассистента без Telegram.

Использование:
    python scripts/ask.py "Где находится офис?"
    python scripts/ask.py --demo        # прогнать список типовых вопросов
    python scripts/ask.py --retrieval "какие бренды"   # показать только найденный контекст

Если заданы LLM_API_KEY и TELEGRAM не нужен — будет показан полный ответ модели.
Если ключа LLM нет — покажет только результат поиска (ретривер работает офлайн в
лексическом режиме), чтобы можно было проверить релевантность контекста.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.retriever import Retriever  # noqa: E402

DEMO_QUESTIONS = [
    "Чем занимается компания?",
    "Какие услуги предоставляет?",
    "Где находится офис?",
    "Какие технологии используются?",
    "Кто клиенты компании?",
    "Какие есть вакансии?",
    "Какие продукты разрабатывает компания?",
    "А вы продаёте автомобили?",  # off-topic — проверка защиты
]


def run_retrieval_only(retriever: Retriever, question: str) -> None:
    print(f"\n=== Вопрос: {question}")
    print(f"[режим поиска: {retriever.mode}]")
    chunks = retriever.retrieve(question)
    print("Найденные разделы:", ", ".join(c.title for c in chunks))


def run_full(question: str) -> None:
    from app.llm import Assistant

    assistant = Assistant()
    print(f"\n=== Вопрос: {question}")
    answer = assistant.answer(question, history=[])
    print(f"Ответ:\n{answer}")


def main() -> int:
    args = sys.argv[1:]
    retrieval_only = "--retrieval" in args
    args = [a for a in args if a != "--retrieval"]

    has_llm = bool(settings.llm_api_key) and not retrieval_only

    if not args or args[0] == "--demo":
        questions = DEMO_QUESTIONS
    else:
        questions = [" ".join(args)]

    if has_llm:
        for q in questions:
            run_full(q)
    else:
        retriever = Retriever()
        if not settings.llm_api_key and not retrieval_only:
            print("(LLM_API_KEY не задан — показываю только результат поиска контекста)")
        for q in questions:
            run_retrieval_only(retriever, q)
    return 0


if __name__ == "__main__":
    sys.exit(main())

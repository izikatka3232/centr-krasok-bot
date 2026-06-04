"""Telegram-бот (aiogram 3.x).

Формат — обычный чат: пользователь пишет вопрос, бот отвечает. Меню и команд нет.
Единственное исключение — служебная кнопка /start, которую Telegram показывает при
первом запуске: на неё бот отвечает приветствием.

UX:
  - показывает "печатает...", пока думает;
  - помнит контекст диалога;
  - корректно реагирует на не-текст (голос/фото/стикеры);
  - ограничивает длину ввода;
  - не падает при ошибках LLM (мягкий фолбэк).
"""
from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction
from aiogram.types import Message

from .config import settings
from .dialog import dialog_store
from .llm import Assistant

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("bot")

GREETING = (
    "Здравствуйте! 👋 Я ассистент компании «{company}».\n\n"
    "Спрашивайте о чём угодно: чем мы занимаемся, какие краски и бренды есть, "
    "услуги, адреса салонов, доставка, оплата. Просто напишите вопрос обычным "
    "сообщением."
).format(company=settings.company_name)

NON_TEXT_REPLY = (
    "Я понимаю только текстовые сообщения 🙂 "
    "Напишите ваш вопрос о компании текстом, и я помогу."
)

TOO_LONG_REPLY = (
    "Сообщение слишком длинное. Сократите вопрос, пожалуйста, и отправьте ещё раз."
)

dp = Dispatcher()
assistant: Assistant | None = None  # инициализируется в main()


def _is_start(text: str) -> bool:
    return text.strip().lower() in {"/start", "/start@", "start"}


@dp.message(F.text)
async def handle_text(message: Message) -> None:
    user_id = message.from_user.id
    text = (message.text or "").strip()

    if _is_start(text):
        dialog_store.reset(user_id)
        await message.answer(GREETING)
        return

    if len(text) > settings.max_input_chars:
        await message.answer(TOO_LONG_REPLY)
        return

    await message.bot.send_chat_action(message.chat.id, ChatAction.TYPING)

    history = dialog_store.get_history(user_id)
    # LLM-клиент синхронный — выносим в поток, чтобы не блокировать event loop.
    reply = await asyncio.to_thread(assistant.answer, text, history)

    dialog_store.append_user(user_id, text)
    dialog_store.append_assistant(user_id, reply)

    await message.answer(reply)


@dp.message()
async def handle_non_text(message: Message) -> None:
    await message.answer(NON_TEXT_REPLY)


async def main() -> None:
    global assistant

    settings.validate()
    assistant = Assistant()

    bot = Bot(
        token=settings.telegram_token,
        default=DefaultBotProperties(parse_mode=None),
    )
    log.info("Бот запускается (long polling)...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        log.info("Остановлено.")

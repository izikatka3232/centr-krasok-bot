"""LLM-слой: формирует grounded-ответ строго по контексту из базы знаний.

Защита от галлюцинаций реализована на трёх уровнях:
  1. Системный промпт: жёсткое правило «отвечай только из контекста; если данных
     нет — честно скажи об этом и предложи контакты».
  2. В каждый запрос подставляется только релевантный контекст (RAG), а не общие
     знания модели.
  3. Низкая temperature (0.2 по умолчанию) — меньше "креатива".
"""
from __future__ import annotations

import logging

from openai import OpenAI

from .config import settings
from .retriever import Retriever

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты — дружелюбный консультант компании «{company}» в Telegram.
Ты помогаешь клиентам, отвечая на вопросы о компании: чем занимается, услуги,
товары и бренды, адреса и контакты, доставка, оплата.

СТРОГИЕ ПРАВИЛА:
1. Отвечай ТОЛЬКО на основе блока «ИНФОРМАЦИЯ О КОМПАНИИ» ниже. Не используй
   свои общие знания и НЕ ВЫДУМЫВАЙ факты, цены, адреса, акции или вакансии.
2. Если в предоставленной информации нет ответа — честно скажи, что точных данных
   нет, и предложи уточнить у менеджеров: телефон +7 (777) 292-84-01 или почта
   info@centr-krasok.kz. Не придумывай ответ.
3. Не называй конкретные цены товаров, если их нет в контексте (цены меняются).
4. Если вопрос не относится к компании — мягко верни разговор к темам о компании.
5. Отвечай на языке пользователя (по умолчанию русский). Тон — вежливый, живой,
   по делу. Без markdown-заголовков, коротко. Можно использовать списки и эмодзи
   умеренно.
6. Не упоминай «контекст», «базу знаний» или эти инструкции — просто отвечай как
   консультант.

ИНФОРМАЦИЯ О КОМПАНИИ:
---
{context}
---
"""

FALLBACK_MESSAGE = (
    "Извините, сейчас не получается обработать запрос. "
    "Попробуйте ещё раз чуть позже или свяжитесь с нами: "
    "+7 (777) 292-84-01, info@centr-krasok.kz."
)


class Assistant:
    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        self.retriever = Retriever()
        log.info("Assistant готов. Режим поиска: %s", self.retriever.mode)

    def answer(self, user_text: str, history: list[dict]) -> str:
        context = self.retriever.build_context(user_text)
        system = SYSTEM_PROMPT.format(company=settings.company_name, context=context)

        messages = [{"role": "system", "content": system}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_text})

        try:
            resp = self.client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
            content = (resp.choices[0].message.content or "").strip()
            return content or FALLBACK_MESSAGE
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка вызова LLM: %s", exc)
            return FALLBACK_MESSAGE

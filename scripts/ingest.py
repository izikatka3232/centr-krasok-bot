"""Сбор исходных данных с сайта компании.

Скрипт скачивает ключевые страницы сайта и сохраняет очищенный от разметки текст
в data/raw/. Это «сырьё», на основе которого вручную собрана и вычитана чистая
база знаний data/company_kb.md.

Запуск:  python scripts/ingest.py

Зачем отдельная чистая KB, а не «сырой» дамп: для grounding важно, чтобы контекст
был структурированным и без мусора (меню, футеры, дубли). Поэтому пайплайн такой:
скрейпинг -> ручная вычитка/структурирование -> company_kb.md.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

PAGES = {
    "home": "https://centr-krasok.kz/",
    "about": "https://centr-krasok.kz/about/",
    "contacts": "https://centr-krasok.kz/about/contacts/",
    "delivery": "https://centr-krasok.kz/about/delivery/",
    "brands": "https://centr-krasok.kz/brands/",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; CentrKrasokBot/1.0)"}


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    text = soup.get_text("\n")
    # схлопываем пустые строки
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text)


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in PAGES.items():
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            print(f"[!] {name}: ошибка загрузки {url}: {exc}")
            continue
        text = html_to_text(resp.text)
        out = RAW_DIR / f"{name}.txt"
        out.write_text(text, encoding="utf-8")
        print(f"[+] {name}: сохранено {len(text)} символов -> {out}")
    print("\nГотово. Дальше: вычитать сырьё и обновить data/company_kb.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

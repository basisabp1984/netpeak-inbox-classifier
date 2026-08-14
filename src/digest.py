"""Отправка итогового дайджеста в Telegram — опциональный пункт ТЗ.

Отдельный модуль и отдельная команда: пайплайн не должен зависеть от того,
настроен ли мессенджер. Дайджест читает готовый output.json и ничего не
пересчитывает — цифры обязаны совпадать с отчётом.

Запуск:
    python -m src.digest                      # из output.json
    python -m src.digest --dry-run            # показать текст, не отправляя
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from .models import RunResult

TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"


def build_digest(result: RunResult) -> str:
    """Короткая сводка для мессенджера.

    Формат намеренно сжатый: дайджест читают с телефона. Подробности —
    в report.md, сюда идёт только то, на что нужно среагировать.
    """
    ok = [i for i in result.items if i.status == "ok" and i.classification]
    failed = [i for i in result.items if i.status == "failed"]

    by_cat = Counter(i.classification.category.value for i in ok)
    by_pri = Counter(i.classification.priority.value for i in ok)
    need = [i for i in ok if i.classification.needs_clarification]
    high = [i for i in ok if i.classification.priority.value == "high"]
    dups = [i for i in result.items if i.possible_duplicate_of]

    lines = [
        "<b>Дайджест вхідних запитів</b>",
        f"Оброблено: <b>{result.meta.total}</b> · класифіковано: {result.meta.ok}"
        + (f" · збоїв: {result.meta.failed}" if result.meta.failed else ""),
        "",
        "<b>За категоріями</b>",
    ]
    for cat, count in by_cat.most_common():
        lines.append(f"• {cat}: {count}")

    lines += ["", "<b>За пріоритетом</b>"]
    for pri in ("high", "medium", "low"):
        if by_pri.get(pri):
            lines.append(f"• {pri}: {by_pri[pri]}")

    if high:
        lines += ["", f"<b>🔥 Термінові — {len(high)}</b>"]
        for item in high:
            lines.append(f"• <b>{item.id}</b>: {_esc(item.classification.short_summary)}")

    if need:
        lines += ["", f"<b>❓ Потребують уточнення — {len(need)}</b>"]
        for item in need:
            lines.append(f"• <b>{item.id}</b>: {_esc(item.classification.short_summary)}")

    if dups:
        lines += ["", f"<b>♻️ Ймовірні дублі — {len(dups)}</b>"]
        for item in dups:
            lines.append(f"• {item.id} ≈ {item.possible_duplicate_of}")

    if failed:
        lines += ["", f"<b>⚠️ Не вдалося класифікувати — {len(failed)}</b>"]
        for item in failed:
            lines.append(f"• {item.id}")

    return "\n".join(lines)


def _esc(text: str) -> str:
    """Telegram HTML-parse-mode: экранируем то, что он считает разметкой."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def send(text: str, token: str, chat_id: str) -> None:
    payload = urllib.parse.urlencode(
        {"chat_id": chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": "true"}
    ).encode()

    req = urllib.request.Request(TELEGRAM_API.format(token=token), data=payload)
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read())
    if not body.get("ok"):
        raise RuntimeError(f"Telegram API вернул ошибку: {body}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="python -m src.digest", description="Дайджест в Telegram.")
    p.add_argument("--input", default="output.json", help="результат работы пайплайна")
    p.add_argument("--dry-run", action="store_true", help="показать текст, не отправляя")
    args = p.parse_args(argv)

    path = Path(args.input)
    if not path.exists():
        print(f"Нет {path} — сначала запусти `python -m src.main`", file=sys.stderr)
        return 2

    result = RunResult.model_validate_json(path.read_text(encoding="utf-8"))
    text = build_digest(result)

    if args.dry_run:
        print(text)
        return 0

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print(
            "Нет TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID в .env.\n"
            "Посмотреть текст без отправки: python -m src.digest --dry-run",
            file=sys.stderr,
        )
        return 2

    try:
        send(text, token, chat_id)
    except (urllib.error.URLError, RuntimeError) as exc:
        print(f"Не удалось отправить: {exc}", file=sys.stderr)
        return 1

    print("Дайджест отправлен.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

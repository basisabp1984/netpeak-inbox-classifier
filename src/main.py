"""CLI: input_requests.csv -> output.json + report.md

Запуск:
    python -m src.main
    python -m src.main --input data.csv --no-cache --limit 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .classify import process_all
from .dedupe import mark_duplicates
from .io_csv import CsvContractError, read_requests
from .llm import PROMPT_VERSION, Classifier
from .models import RunMeta, RunResult
from .report import build_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m src.main",
        description="Классификация входящих запросов через LLM.",
    )
    p.add_argument("--input", default="input_requests.csv", help="входной CSV")
    p.add_argument("--output", default="output.json", help="файл результата")
    p.add_argument("--report", default="report.md", help="файл отчёта")
    p.add_argument("--limit", type=int, default=None, help="обработать только первые N (для отладки)")
    p.add_argument("--concurrency", type=int, default=None, help="параллельных запросов")
    p.add_argument("--no-cache", action="store_true", help="не использовать кэш ответов")
    p.add_argument("--cache-dir", default=".cache", help="папка кэша")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    # 1. Чтение и валидация входа
    try:
        requests = read_requests(args.input)
    except CsvContractError as exc:
        print(f"Ошибка входных данных: {exc}", file=sys.stderr)
        return 2

    if args.limit:
        requests = requests[: args.limit]
    print(f"Прочитано записей: {len(requests)}")

    # 2. Классификация
    try:
        classifier = Classifier(
            cache_dir=None if args.no_cache else Path(args.cache_dir),
        )
    except RuntimeError as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return 2

    import os

    concurrency = args.concurrency or int(os.getenv("LLM_CONCURRENCY", "5"))
    print(f"Классификация через {classifier.model} (параллельно: {concurrency})...")
    items = process_all(requests, classifier, concurrency=concurrency)

    # 3. Дедупликация — детерминированно, без LLM
    items = mark_duplicates(items)

    # 4. Сборка результата
    ok = sum(1 for i in items if i.status == "ok")
    result = RunResult(
        meta=RunMeta(
            model=classifier.model,
            temperature=classifier.temperature,
            total=len(items),
            ok=ok,
            failed=len(items) - ok,
            prompt_version=PROMPT_VERSION,
        ),
        items=items,
    )

    # Директорию создаём сами: путь может указывать в ещё не существующую папку
    # (например, примонтированный том в Docker). Падать после того, как работа
    # с LLM уже оплачена, — худший из возможных моментов.
    payload = result.model_dump_json(indent=2, exclude_none=False)
    try:
        for target, content in ((args.output, payload), (args.report, build_report(result))):
            path = Path(target)
            if path.parent != Path(""):
                path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    except OSError as exc:
        # Работа с LLM уже оплачена — терять её из-за проблемы с путём нельзя.
        fallback = Path("output.fallback.json")
        fallback.write_text(payload, encoding="utf-8")
        print(f"Не удалось записать в {args.output}: {exc}", file=sys.stderr)
        print(f"Результат сохранён в {fallback.resolve()}", file=sys.stderr)
        return 1

    print(f"\nГотово. Успешно: {ok}, сбоев: {len(items) - ok}")
    print(f"  {args.output}")
    print(f"  {args.report}")

    # Ненулевой код, если что-то не классифицировано: заметно в CI.
    return 0 if ok == len(items) else 1


if __name__ == "__main__":
    raise SystemExit(main())

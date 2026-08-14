"""Чтение входного CSV.

Про кодировку. Файл — UTF-8 без BOM. На Windows дефолтная локаль Python
это cp1251, поэтому encoding указан ЯВНО: без него кириллица превратится
в мусор ещё до LLM, и модель будет классифицировать кракозябры.
utf-8-sig выбран вместо utf-8, чтобы файл с BOM (например, пересохранённый
из Excel) тоже читался — BOM будет молча съеден, а не приклеен к имени
первой колонки.

newline="" обязателен: в файле CRLF, а raw_text может содержать переносы
внутри кавычек. Без этого параметра csv-модуль побьёт такие строки.
"""

from __future__ import annotations

import csv
from pathlib import Path

from pydantic import ValidationError

from .models import InputRequest

REQUIRED_COLUMNS = {"id", "channel", "timestamp", "raw_text"}


class CsvContractError(Exception):
    """Входной файл не соответствует ожидаемой структуре."""


def read_requests(path: str | Path) -> list[InputRequest]:
    """Читает CSV и возвращает валидированные записи.

    Падает сразу, если файла нет или колонки не те: это ошибка окружения,
    а не данных, и продолжать с ней бессмысленно. А вот битую отдельную
    строку пропускаем с предупреждением — одна плохая строка не должна
    ронять обработку остальных.
    """
    path = Path(path)
    if not path.exists():
        raise CsvContractError(f"Файл не найден: {path}")

    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise CsvContractError(f"Файл пуст: {path}")

        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise CsvContractError(
                f"В CSV нет обязательных колонок: {sorted(missing)}. "
                f"Найдены: {reader.fieldnames}"
            )

        requests: list[InputRequest] = []
        for line_no, row in enumerate(reader, start=2):
            try:
                requests.append(
                    InputRequest(
                        id=row["id"],
                        channel=row["channel"],
                        timestamp=row["timestamp"],
                        raw_text=row["raw_text"] or "",
                    )
                )
            except ValidationError as exc:
                print(f"[warn] строка {line_no} пропущена — не прошла валидацию: {exc.error_count()} ошибок")

    if not requests:
        raise CsvContractError(f"Не удалось прочитать ни одной записи из {path}")

    return requests

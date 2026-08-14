"""Оркестрация: строка CSV -> ProcessedItem.

Главный инвариант: на выходе столько же записей, сколько на входе.
Сбой любой отдельной записи не прерывает обработку остальных и не удаляет
её из результата — она получает status="failed" и попадает в отчёт.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .llm import Classifier, LlmFailure
from .models import (
    Category,
    Classification,
    InputRequest,
    Language,
    Priority,
    ProcessedItem,
)

# Порог, ниже которого текст заведомо не несёт содержания.
# «хлопці треба бот» = 16 символов и это уже осмысленный (хоть и размытый)
# запрос, поэтому порог низкий: отсекаем только реально пустое.
MIN_MEANINGFUL_LENGTH = 3


def process_one(request: InputRequest, classifier: Classifier) -> ProcessedItem:
    base = dict(
        id=request.id,
        channel=request.channel,
        timestamp=request.timestamp,
        raw_text=request.raw_text,
    )

    # Пустой текст в LLM не отправляем: ответ предопределён, а токены платные.
    if len(request.raw_text.strip()) < MIN_MEANINGFUL_LENGTH:
        return ProcessedItem(
            **base,
            status="ok",
            attempts=0,
            classification=Classification(
                category=Category.OUT_OF_SCOPE,
                target_department=None,
                priority=Priority.LOW,
                short_summary="Порожній запит без змісту",
                requested_actions=[],
                needs_clarification=True,
                confidence=1.0,
                language=Language.UK,
                is_actionable=False,
                clarification_questions=["Уточніть, будь ласка, суть запиту"],
            ),
        )

    try:
        classification, attempts = classifier.classify(
            raw_text=request.raw_text,
            channel=request.channel,
            timestamp=request.timestamp,
        )
        return ProcessedItem(**base, status="ok", classification=classification, attempts=attempts)

    except LlmFailure as exc:
        # Запись сохраняется. Потерять её было бы хуже, чем пометить сбойной.
        return ProcessedItem(
            **base,
            status="failed",
            error=str(exc),
            raw_llm_output=exc.raw_output,
            attempts=exc.attempts,
        )

    except Exception as exc:  # noqa: BLE001 — последний рубеж, пайплайн не должен падать
        return ProcessedItem(
            **base,
            status="failed",
            error=f"неожиданная ошибка: {type(exc).__name__}: {exc}",
            attempts=1,
        )


def process_all(
    requests: list[InputRequest],
    classifier: Classifier,
    concurrency: int = 5,
    progress: bool = True,
) -> list[ProcessedItem]:
    """Обрабатывает все запросы параллельно, сохраняя исходный порядок.

    Параллелизм здесь — не украшение: на 18 записях экономия секунды,
    но на нескольких тысячах последовательный прогон нереален (см. README).
    """
    results: list[ProcessedItem | None] = [None] * len(requests)

    def work(idx_req: tuple[int, InputRequest]) -> None:
        idx, req = idx_req
        item = process_one(req, classifier)
        results[idx] = item
        if progress:
            mark = "ok" if item.status == "ok" else "FAILED"
            print(f"  [{idx + 1}/{len(requests)}] {req.id} — {mark}")

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        list(pool.map(work, enumerate(requests)))

    missing = [i for i, r in enumerate(results) if r is None]
    if missing:  # защита инварианта: ни одна запись не пропала
        raise RuntimeError(f"Потеряны записи на позициях {missing}")

    return [r for r in results if r is not None]

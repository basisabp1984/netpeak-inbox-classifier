"""End-to-end тест пайплайна на реальных 18 записях, но с подменённой LLM.

Проверяет главный инвариант: сколько записей на входе, столько и на выходе,
даже когда часть запросов гарантированно сбоит.
"""

from __future__ import annotations

import json

from src.classify import process_all
from src.dedupe import mark_duplicates
from src.io_csv import read_requests
from src.llm import Classifier, LlmFailure
from src.models import RunMeta, RunResult
from src.report import build_report

VALID = json.dumps(
    {
        "category": "автоматизація",
        "target_department": "маркетинг",
        "priority": "medium",
        "short_summary": "Автоматизувати звіт по Google Ads",
        "requested_actions": ["зробити щотижневий звіт"],
        "needs_clarification": False,
        "confidence": 0.85,
        "language": "uk",
        "is_actionable": True,
        "clarification_questions": [],
    },
    ensure_ascii=False,
)


FAILING_IDS = {"REQ-004", "REQ-009"}


class FakeClassifier(Classifier):
    """Заданные записи сбоят на ВСЕХ попытках — так проверяется, что запись
    доживает до результата со status="failed", а не исчезает.

    Сбой привязан к тексту запроса, а не к счётчику вызовов: при параллельной
    обработке порядок вызовов недетерминирован, и счётчик давал бы плавающий
    результат. Плюс одиночный сбойный ответ вытягивается retry — чтобы запись
    действительно упала, ошибаться должны все попытки.
    """

    def __init__(self, failing_texts: set[str] | None = None):
        super().__init__(api_key="test", cache_dir=None)
        self.failing_texts = failing_texts or set()

    def _call_api(self, messages):
        user_content = "".join(m["content"] for m in messages if m["role"] == "user")
        if any(t in user_content for t in self.failing_texts):
            return "вибачте, не можу"  # не JSON -> невалидно на каждой попытке
        return VALID


def _fake_for(requests):
    """Клиент, который валит ровно записи из FAILING_IDS."""
    texts = {r.raw_text for r in requests if r.id in FAILING_IDS}
    return FakeClassifier(failing_texts=texts)


def test_pipeline_keeps_every_record():
    requests = read_requests("input_requests.csv")
    items = process_all(requests, _fake_for(requests), concurrency=2, progress=False)

    assert len(items) == len(requests) == 18
    assert {i.id for i in items} == {r.id for r in requests}
    assert [i.id for i in items] == [r.id for r in requests]  # порядок сохранён


def test_failed_records_carry_diagnostics():
    requests = read_requests("input_requests.csv")
    items = process_all(requests, _fake_for(requests), concurrency=1, progress=False)

    failed = [i for i in items if i.status == "failed"]
    assert {i.id for i in failed} == FAILING_IDS
    for item in failed:
        assert item.classification is None
        assert item.error
        assert item.raw_llm_output == "вибачте, не можу"
        assert item.raw_text  # исходный текст не потерян


def test_duplicate_pair_is_detected():
    """REQ-013 просит тот же отчёт по Google Ads, что и REQ-001."""
    requests = read_requests("input_requests.csv")
    items = mark_duplicates(process_all(requests, _fake_for(requests), concurrency=2, progress=False))

    by_id = {i.id: i for i in items}
    assert by_id["REQ-013"].possible_duplicate_of == "REQ-001"

    # ложных срабатываний быть не должно
    flagged = [i.id for i in items if i.possible_duplicate_of]
    assert flagged == ["REQ-013"]


def test_report_counts_match_output():
    requests = read_requests("input_requests.csv")
    items = mark_duplicates(process_all(requests, _fake_for(requests), concurrency=2, progress=False))
    ok = sum(1 for i in items if i.status == "ok")

    result = RunResult(
        meta=RunMeta(
            model="fake", temperature=0.0, total=len(items),
            ok=ok, failed=len(items) - ok, prompt_version="test",
        ),
        items=items,
    )
    report = build_report(result)

    assert f"Оброблено **{len(items)}**" in report
    assert f"Успішно класифіковано: **{ok}**" in report
    assert "Ймовірні дублі — 1" in report
    assert "REQ-013" in report

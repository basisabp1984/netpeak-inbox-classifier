"""Тесты обработки невалидного вывода LLM — ядро пункта 3 ТЗ.

Сети здесь нет: API-вызов подменяется, чтобы гарантированно воспроизвести
те самые сбои, ради которых написана защита. Проверять это на живой модели
нельзя — она обычно отвечает правильно, и баг всплыл бы у заказчика.
"""

from __future__ import annotations

import json

import pytest

from src.llm import Classifier, LlmFailure

VALID_JSON = json.dumps(
    {
        "category": "автоматизація",
        "target_department": "маркетинг",
        "priority": "medium",
        "short_summary": "Автоматизувати звіт",
        "requested_actions": ["зробити звіт"],
        "needs_clarification": False,
        "confidence": 0.8,
        "language": "uk",
        "is_actionable": True,
        "clarification_questions": [],
    },
    ensure_ascii=False,
)


@pytest.fixture
def clf(tmp_path):
    return Classifier(api_key="test-key", model="gpt-4o-mini", max_retries=2, cache_dir=None)


def _scripted(monkeypatch, clf, responses: list[str]):
    """Подменяет вызов API заранее заданной последовательностью ответов."""
    calls = {"n": 0}

    def fake(messages):
        i = calls["n"]
        calls["n"] += 1
        return responses[min(i, len(responses) - 1)]

    monkeypatch.setattr(clf, "_call_api", fake)
    return calls


def test_valid_response_first_try(monkeypatch, clf):
    _scripted(monkeypatch, clf, [VALID_JSON])
    result, attempts = clf.classify("треба звіт", "Slack", "2026-06-08 09:14")
    assert result.category.value == "автоматизація"
    assert attempts == 1


def test_not_json_then_valid(monkeypatch, clf):
    """Модель ответила прозой вместо JSON — retry должен вытащить."""
    calls = _scripted(monkeypatch, clf, ["Звичайно! Ось відповідь:", VALID_JSON])
    result, attempts = clf.classify("треба звіт", "Slack", "2026-06-08 09:14")
    assert attempts == 2
    assert calls["n"] == 2
    assert result.priority.value == "medium"


def test_invented_category_then_valid(monkeypatch, clf):
    """Модель выдумала категорию вне списка ТЗ."""
    bad = json.loads(VALID_JSON) | {"category": "інше"}
    _scripted(monkeypatch, clf, [json.dumps(bad, ensure_ascii=False), VALID_JSON])
    result, attempts = clf.classify("текст", "Email", "2026-06-08 10:00")
    assert attempts == 2
    assert result.category.value == "автоматизація"


def test_all_attempts_invalid_raises_with_raw_output(monkeypatch, clf):
    """Главный сценарий: модель так и не справилась.

    Ожидание — не молчаливая потеря и не падение пайплайна, а исключение,
    несущее сырой ответ для отладки.
    """
    _scripted(monkeypatch, clf, ["не JSON вообще"])
    with pytest.raises(LlmFailure) as exc:
        clf.classify("текст", "Telegram", "2026-06-08 11:00")

    assert exc.value.raw_output == "не JSON вообще"
    assert exc.value.attempts == 3  # 1 основная + 2 retry


def test_retry_feeds_error_back_to_model(monkeypatch, clf):
    """Retry должен быть осмысленным: модель получает текст своей ошибки."""
    seen: list[list[dict]] = []

    def fake(messages):
        seen.append([dict(m) for m in messages])
        return VALID_JSON if len(seen) > 1 else "{}"

    monkeypatch.setattr(clf, "_call_api", fake)
    clf.classify("текст", "Slack", "2026-06-08 09:00")

    assert len(seen) == 2
    correction = seen[1][-1]["content"]
    assert "не пройшла валідацію" in correction
    assert "category" in correction  # названо конкретное поле


def test_cache_hit_skips_api(monkeypatch, tmp_path):
    """Кэш экономит вызовы при повторном прогоне."""
    c = Classifier(api_key="k", model="gpt-4o-mini", cache_dir=tmp_path)
    calls = _scripted(monkeypatch, c, [VALID_JSON])

    c.classify("однаковий текст", "Slack", "2026-06-08 09:00")
    assert calls["n"] == 1

    result, attempts = c.classify("однаковий текст", "Slack", "2026-06-08 09:00")
    assert calls["n"] == 1  # второй раз API не дёргался
    assert attempts == 0
    assert result.category.value == "автоматизація"


def test_missing_api_key_fails_loudly(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        Classifier(api_key=None)

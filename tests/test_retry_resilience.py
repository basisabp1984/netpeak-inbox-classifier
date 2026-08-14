"""Тесты устойчивости retry — по итогам код-ревью.

Два дефекта, которые не ловились прежними тестами:

1. LlmFailure, поднятый внутри _call_api (отказ модели, обрыв по длине),
   пролетал мимо цикла retry — повторы не тратились, запись падала сразу.
2. При 429/таймауте повторы шли мгновенно, упираясь в тот же лимит.
   README честно называл это нерешённым; теперь решено.

Задержки здесь подменяются: тест не должен спать по-настоящему.
"""

from __future__ import annotations

import json

import pytest
from openai import APITimeoutError, RateLimitError

from src.llm import Classifier, LlmFailure, _retry_after_seconds

VALID = json.dumps(
    {
        "category": "автоматизація", "target_department": "маркетинг", "priority": "medium",
        "short_summary": "Автоматизувати звіт", "requested_actions": ["зробити"],
        "needs_clarification": False, "confidence": 0.8, "language": "uk",
        "is_actionable": True, "clarification_questions": [],
    },
    ensure_ascii=False,
)


@pytest.fixture
def clf(monkeypatch):
    c = Classifier(api_key="test", model="gpt-4o-mini", max_retries=2, cache_dir=None)
    slept: list[float] = []
    monkeypatch.setattr("src.llm.time.sleep", lambda s: slept.append(s))
    c._slept = slept  # type: ignore[attr-defined]
    return c


class FakeResponse:
    def __init__(self, headers: dict):
        self.headers = headers


class FakeRateLimit(RateLimitError):
    """Подделка 429 без конструктора openai.

    Настоящий RateLimitError требует полноценный httpx.Response. Нам нужен
    только атрибут `response.headers`, который читает _retry_after_seconds,
    поэтому обходим __init__ базового класса.
    """

    def __init__(self, headers: dict | None = None):
        Exception.__init__(self, "rate limited")
        self.response = FakeResponse(headers or {})


def _rate_limit(headers: dict | None = None) -> FakeRateLimit:
    return FakeRateLimit(headers)


# ---------------------------------------------------------------- дефект 1


def test_llm_failure_inside_call_api_is_retried(clf, monkeypatch):
    """Отказ модели на первой попытке — вторая должна состояться."""
    calls = {"n": 0}

    def fake(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise LlmFailure("модель отказалась отвечать: refusal", None, 1)
        return VALID

    monkeypatch.setattr(clf, "_call_api", fake)
    result, attempts = clf.classify("текст", "Slack", "2026-06-08 09:00")

    assert calls["n"] == 2, "повтор не состоялся — LlmFailure пролетел мимо цикла"
    assert attempts == 2
    assert result.category.value == "автоматизація"


def test_persistent_refusal_exhausts_attempts(clf, monkeypatch):
    """Если модель отказывает всегда — тратятся ВСЕ попытки, а не одна."""
    calls = {"n": 0}

    def fake(messages):
        calls["n"] += 1
        raise LlmFailure("ответ обрезан по лимиту токенов", "обрывок...", 1)

    monkeypatch.setattr(clf, "_call_api", fake)
    with pytest.raises(LlmFailure) as exc:
        clf.classify("текст", "Email", "2026-06-08 10:00")

    assert calls["n"] == 3, f"использовано попыток: {calls['n']}, ожидалось 3"
    assert exc.value.attempts == 3
    assert exc.value.raw_output == "обрывок..."


# ---------------------------------------------------------------- дефект 2


def test_rate_limit_triggers_backoff(clf, monkeypatch):
    calls = {"n": 0}

    def fake(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _rate_limit()
        return VALID

    monkeypatch.setattr(clf, "_call_api", fake)
    clf.classify("текст", "Slack", "2026-06-08 09:00")

    assert clf._slept, "при 429 повтор пошёл мгновенно, без задержки"
    assert clf._slept[0] > 0


def test_retry_after_header_is_respected(clf, monkeypatch):
    """Сервер сказал, когда можно — собственная формула его не улучшит."""
    calls = {"n": 0}

    def fake(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _rate_limit({"retry-after": "7"})
        return VALID

    monkeypatch.setattr(clf, "_call_api", fake)
    clf.classify("текст", "Slack", "2026-06-08 09:00")

    assert clf._slept[0] == 7.0


def test_backoff_grows_between_attempts(clf, monkeypatch):
    """Задержка должна расти, а не оставаться постоянной."""
    monkeypatch.setattr("src.llm.random.random", lambda: 0.5)  # убираем джиттер

    def fake(messages):
        raise _rate_limit()

    monkeypatch.setattr(clf, "_call_api", fake)
    with pytest.raises(LlmFailure):
        clf.classify("текст", "Slack", "2026-06-08 09:00")

    assert len(clf._slept) >= 2
    assert clf._slept[1] > clf._slept[0], f"задержки не растут: {clf._slept}"


def test_backoff_is_capped(clf, monkeypatch):
    """Задержка не должна уходить в бесконечность."""
    clf.max_backoff = 5
    monkeypatch.setattr("src.llm.random.random", lambda: 1.0)

    def fake(messages):
        raise _rate_limit({"retry-after": "600"})

    monkeypatch.setattr(clf, "_call_api", fake)
    with pytest.raises(LlmFailure):
        clf.classify("текст", "Slack", "2026-06-08 09:00")

    assert all(s <= 5 for s in clf._slept), f"потолок не сработал: {clf._slept}"


def test_timeout_also_backs_off(clf, monkeypatch):
    def fake(messages):
        raise APITimeoutError(request=None)

    monkeypatch.setattr(clf, "_call_api", fake)
    with pytest.raises(LlmFailure):
        clf.classify("текст", "Telegram", "2026-06-08 11:00")

    assert clf._slept, "таймаут не вызвал задержку перед повтором"


# ---------------------------------------------------------------- вспомогательное


@pytest.mark.parametrize("headers,expected", [
    ({"retry-after": "3"}, 3.0),
    ({"Retry-After": "1.5"}, 1.5),
    ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None),  # HTTP-date не парсим
    ({}, None),
    ({"retry-after": "-5"}, 0.0),
])
def test_retry_after_parsing(headers, expected):
    assert _retry_after_seconds(_rate_limit(headers)) == expected


def test_no_sleep_on_validation_error(clf, monkeypatch):
    """Невалидный JSON — не повод ждать: модель доступна, дело в ответе."""
    calls = {"n": 0}

    def fake(messages):
        calls["n"] += 1
        return "не json" if calls["n"] == 1 else VALID

    monkeypatch.setattr(clf, "_call_api", fake)
    clf.classify("текст", "Slack", "2026-06-08 09:00")

    assert not clf._slept, "задержка при ошибке валидации только тратит время"

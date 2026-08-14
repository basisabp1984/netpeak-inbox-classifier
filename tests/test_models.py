"""Тесты контракта — без сети.

Проверяем именно то, ради чего контракт существует: что типичные способы
LLM «почти попасть» в формат либо чинятся нормализацией, либо отвергаются.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.models import Category, Classification, Language, Priority

VALID = {
    "category": "автоматизація",
    "target_department": "маркетинг",
    "priority": "high",
    "short_summary": "Автоматизувати щотижневий звіт",
    "requested_actions": ["зробити вигрузку"],
    "needs_clarification": False,
    "confidence": 0.9,
    "language": "uk",
    "is_actionable": True,
    "clarification_questions": [],
}


def test_valid_payload_parses():
    c = Classification.model_validate(VALID)
    assert c.category is Category.AUTOMATION
    assert c.priority is Priority.HIGH
    assert c.language is Language.UK


def test_invented_category_is_rejected():
    """Главная защита: модель выдумала категорию вне списка ТЗ."""
    payload = VALID | {"category": "інше"}
    with pytest.raises(ValidationError):
        Classification.model_validate(payload)


def test_extra_field_is_rejected():
    """Лишнее поле = модель отклонилась от контракта, хотим знать."""
    payload = VALID | {"urgency_score": 10}
    with pytest.raises(ValidationError):
        Classification.model_validate(payload)


def test_confidence_out_of_range_is_rejected():
    with pytest.raises(ValidationError):
        Classification.model_validate(VALID | {"confidence": 1.5})


@pytest.mark.parametrize("junk", ["", "  ", "null", "невідомо", "N/A"])
def test_department_junk_becomes_none(junk):
    """LLM вместо null отдаёт пустую строку или слово 'невідомо'."""
    c = Classification.model_validate(VALID | {"target_department": junk})
    assert c.target_department is None


def test_string_instead_of_list_is_normalized():
    """Классика: одно действие отдано строкой, а не списком."""
    c = Classification.model_validate(VALID | {"requested_actions": "полагодити парсер"})
    assert c.requested_actions == ["полагодити парсер"]


def test_empty_actions_allowed():
    """REQ-002 «хлопці треба бот» — действий нет, и это валидно."""
    c = Classification.model_validate(VALID | {"requested_actions": [], "needs_clarification": True})
    assert c.requested_actions == []
    assert c.needs_clarification is True


def test_summary_cannot_be_empty():
    with pytest.raises(ValidationError):
        Classification.model_validate(VALID | {"short_summary": ""})

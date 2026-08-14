"""Контракт данных на всех швах пайплайна.

Это единственный источник истины о том, что считается валидными данными.
LLM — недетерминированный компонент: она может вернуть текст вместо JSON,
выдумать категорию или отдать "true" строкой. Ни один такой ответ не должен
пройти дальше этого модуля.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    """Категории строго из ТЗ. Расширять нельзя — агрегаты в отчёте
    считаются по этому списку, и любое лишнее значение сломает сопоставимость."""

    AUTOMATION = "автоматизація"
    INTEGRATION = "інтеграція"
    ANALYTICS = "звіт/аналітика"
    BUG = "баг/підтримка"
    QUESTION = "питання/консультація"
    OUT_OF_SCOPE = "поза скоупом"


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Language(str, Enum):
    """Расширение схемы: в данных есть запрос целиком на английском
    с украинским хвостом (REQ-006). Язык влияет на качество разбора,
    и его полезно видеть явно, а не догадываться."""

    UK = "uk"
    EN = "en"
    MIXED = "mixed"


class InputRequest(BaseModel):
    """Строка входного CSV. Валидируется до всякого обращения к LLM:
    битый вход дешевле отсечь здесь, чем платить за него токенами."""

    id: str = Field(min_length=1)
    channel: str = Field(min_length=1)
    timestamp: str
    raw_text: str

    @field_validator("id", "channel", "timestamp", "raw_text", mode="before")
    @classmethod
    def _strip(cls, v: object) -> object:
        return v.strip() if isinstance(v, str) else v

    @property
    def is_empty(self) -> bool:
        """Пустой текст в LLM не отправляем — ответ предопределён."""
        return not self.raw_text.strip()


class Classification(BaseModel):
    """То, что мы требуем от LLM. Модель отдаёт JSON ровно этой формы;
    несоответствие = ошибка валидации, а не 'почти подошло'.

    model_config forbid: лишнее поле от модели — тоже сигнал, что она
    отклонилась от контракта, и мы хотим об этом знать, а не молча съесть.
    """

    model_config = {"extra": "forbid"}

    # --- обязательные поля из ТЗ ---
    category: Category
    target_department: str | None = Field(
        default=None,
        description="Отдел-заказчик или null, если из текста не следует",
    )
    priority: Priority
    short_summary: str = Field(min_length=1, max_length=400)
    requested_actions: list[str] = Field(default_factory=list)
    needs_clarification: bool

    # --- расширение схемы (обосновано в README) ---
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Уверенность модели: отделяет надёжный разбор от угадывания",
    )
    language: Language
    is_actionable: bool = Field(
        description="Требует ли запрос работы AI-юнита вообще. "
        "Отделяет 'размыто' (нужно уточнить) от 'не наша задача' (благодарность, закупка ноутбука)",
    )
    clarification_questions: list[str] = Field(
        default_factory=list,
        description="Что именно спросить. Флаг needs_clarification без вопроса бесполезен",
    )

    @field_validator("target_department", mode="before")
    @classmethod
    def _empty_to_none(cls, v: object) -> object:
        """LLM склонна отдавать "", "null", "невідомо" вместо настоящего null."""
        if isinstance(v, str):
            cleaned = v.strip()
            if cleaned.lower() in {"", "null", "none", "n/a", "невідомо", "не вказано"}:
                return None
            return cleaned
        return v

    @field_validator("requested_actions", "clarification_questions", mode="before")
    @classmethod
    def _normalize_list(cls, v: object) -> object:
        """Модель иногда отдаёт строку вместо списка из одного элемента."""
        if isinstance(v, str):
            cleaned = v.strip()
            return [cleaned] if cleaned else []
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return v


class ProcessedItem(BaseModel):
    """Итоговая запись в output.json.

    Ключевое свойство: запись существует ВСЕГДА, даже если LLM не справилась.
    Провал одной строки не должен приводить к её исчезновению из результата —
    иначе тихая потеря данных, которую никто не заметит.
    """

    id: str
    channel: str
    timestamp: str
    raw_text: str

    status: Literal["ok", "failed"]
    classification: Classification | None = None

    # заполняется только при status="failed"
    error: str | None = None
    raw_llm_output: str | None = None

    attempts: int = Field(default=1, description="Сколько раз спрашивали модель")
    possible_duplicate_of: str | None = Field(
        default=None,
        description="id похожего запроса; считается детерминированно, без LLM",
    )


class RunMeta(BaseModel):
    """Метаданные прогона — чтобы результат можно было отладить и сравнить."""

    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    model: str
    temperature: float
    total: int
    ok: int
    failed: int
    prompt_version: str


class RunResult(BaseModel):
    """Корень output.json. Объект, а не голый массив — чтобы отчёт и отладка
    имели опору на meta, и чтобы формат можно было расширять без ломки."""

    meta: RunMeta
    items: list[ProcessedItem]

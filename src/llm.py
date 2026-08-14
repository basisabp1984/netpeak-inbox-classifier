"""Клиент LLM: запрос, валидация ответа, retry с обратной связью.

Здесь реализован пункт 3 ТЗ — «корректно обрабатывает случаи, когда модель
вернула невалидные данные». Оборона трёхслойная (одна проверка = ноль проверок):

  1. Structured Outputs на стороне API — модель обязана вернуть JSON по схеме.
     Снижает вероятность мусора, но НЕ гарантирует: возможен отказ (refusal),
     обрыв по длине, сетевая ошибка.
  2. Pydantic-валидация у нас — единственный источник истины. Всё, что не
     прошло её, считается невалидным, даже если API отчитался успехом.
  3. Retry с текстом ошибки обратно в модель: «ты вернул X, ожидалось Y».
     Модель видит конкретную претензию, а не просто повтор запроса.

Если все попытки исчерпаны — исключение с сырым ответом внутри. Вызывающий код
превращает его в status="failed", запись при этом не теряется.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path

from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from pydantic import ValidationError

from .models import Classification

PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "classify.md"
# Версия участвует в ключе кэша: правка промпта обязана инвалидировать
# старые ответы, иначе прогон молча вернёт результаты предыдущей версии.
PROMPT_VERSION = "v2"

# Текст запроса подаётся в отдельном блоке с делимитерами: это данные,
# а не инструкции. REQ-014 содержит внешнюю ссылку — снижаем поверхность
# prompt injection (полностью проблема не решается, см. README).
USER_TEMPLATE = """Класифікуй запит.

Канал: {channel}
Час: {timestamp}

<request_text>
{raw_text}
</request_text>"""


class LlmFailure(Exception):
    """Модель не смогла отдать валидный ответ за отведённые попытки."""

    def __init__(self, message: str, raw_output: str | None, attempts: int):
        super().__init__(message)
        self.raw_output = raw_output
        self.attempts = attempts


class Classifier:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_retries: int | None = None,
        cache_dir: Path | None = None,
    ):
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "Нет OPENAI_API_KEY. Скопируй .env.example в .env и впиши ключ."
            )

        self.client = OpenAI(api_key=key, timeout=60.0)
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.temperature = float(temperature if temperature is not None else os.getenv("LLM_TEMPERATURE", "0"))
        self.max_retries = int(max_retries if max_retries is not None else os.getenv("LLM_MAX_RETRIES", "2"))
        self.backoff_base = float(os.getenv("LLM_BACKOFF_BASE", "2"))
        self.max_backoff = float(os.getenv("LLM_MAX_BACKOFF", "30"))
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        self.cache_dir = cache_dir
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---------- кэш ----------
    # Кэш экономит деньги при повторных прогонах, но маскирует недетерминизм
    # модели. Поэтому он опционален и выключается флагом --no-cache (см. README).

    def _cache_key(self, raw_text: str) -> str:
        payload = f"{self.model}|{self.temperature}|{PROMPT_VERSION}|{raw_text}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def _cache_get(self, key: str) -> Classification | None:
        if not self.cache_dir:
            return None
        f = self.cache_dir / f"{key}.json"
        if not f.exists():
            return None
        try:
            return Classification.model_validate_json(f.read_text(encoding="utf-8"))
        except (ValidationError, OSError):
            return None  # битый кэш — просто игнорируем и спросим модель

    def _cache_put(self, key: str, value: Classification) -> None:
        if not self.cache_dir:
            return
        (self.cache_dir / f"{key}.json").write_text(
            value.model_dump_json(indent=2), encoding="utf-8"
        )

    # ---------- основной вызов ----------

    def classify(self, raw_text: str, channel: str, timestamp: str) -> tuple[Classification, int]:
        """Возвращает (классификация, число попыток).

        Бросает LlmFailure, если валидного ответа получить не удалось.
        """
        cache_key = self._cache_key(raw_text)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached, 0

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    channel=channel, timestamp=timestamp, raw_text=raw_text
                ),
            },
        ]

        last_raw: str | None = None
        last_error: str = "неизвестная ошибка"

        for attempt in range(1, self.max_retries + 2):  # 1 основная + max_retries повторов
            try:
                raw = self._call_api(messages)
                last_raw = raw
                result = Classification.model_validate_json(raw)
                self._cache_put(cache_key, result)
                return result, attempt

            except ValidationError as exc:
                # Слой 3: возвращаем модели её ошибку конкретно, а не «попробуй ещё».
                last_error = _format_validation_error(exc)
                messages.append({"role": "assistant", "content": last_raw or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Твоя попередня відповідь не пройшла валідацію:\n"
                            f"{last_error}\n\n"
                            "Виправ ці помилки і поверни JSON строго за схемою. "
                            "Значення категорій і пріоритетів бери РІВНО зі списку."
                        ),
                    }
                )

            except LlmFailure as exc:
                # Отказ модели или обрыв по длине. Раньше это исключение
                # пролетало наружу мимо цикла, и попытки не тратились —
                # запись падала с первого раза, хотя повтор мог помочь.
                last_error = str(exc)
                last_raw = exc.raw_output or last_raw

            except (RateLimitError, APITimeoutError) as exc:
                # Лимиты и таймауты: повторять сразу бессмысленно — нужен
                # backoff, иначе три попытки подряд упрутся в тот же лимит.
                last_error = f"{type(exc).__name__}: {exc}"
                self._sleep_before_retry(attempt, exc)

            except APIError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                self._sleep_before_retry(attempt, exc)

            except json.JSONDecodeError as exc:
                last_error = f"модель вернула не-JSON: {exc}"

        raise LlmFailure(last_error, last_raw, self.max_retries + 1)

    def _sleep_before_retry(self, attempt: int, exc: Exception) -> None:
        """Экспоненциальный backoff с уважением к Retry-After.

        Сервер лучше знает, когда можно повторить: если он прислал заголовок,
        собственная формула его не улучшит. Джиттер — чтобы параллельные
        потоки не пошли на повтор одновременно и не создали новый всплеск.
        """
        retry_after = _retry_after_seconds(exc)
        if retry_after is not None:
            delay = min(retry_after, self.max_backoff)
        else:
            delay = min(self.backoff_base * (2 ** (attempt - 1)), self.max_backoff)
            delay *= 0.5 + random.random()  # джиттер 50–150%

        time.sleep(delay)

    def _call_api(self, messages: list[dict[str, str]]) -> str:
        """Слой 1: Structured Outputs — схема на стороне API."""
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=messages,  # type: ignore[arg-type]
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "classification",
                    "strict": True,
                    "schema": _openai_schema(),
                },
            },
        )

        choice = response.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LlmFailure(f"модель отказалась отвечать: {choice.message.refusal}", None, 1)
        if choice.finish_reason == "length":
            raise LlmFailure("ответ обрезан по лимиту токенов", choice.message.content, 1)

        return choice.message.content or ""


def _retry_after_seconds(exc: Exception) -> float | None:
    """Достаёт Retry-After из ответа, если сервер его прислал."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None  # формат HTTP-date не поддерживаем — упадём на формулу


def _format_validation_error(exc: ValidationError) -> str:
    """Компактный текст ошибок для модели — без питоновского шума."""
    lines = []
    for err in exc.errors()[:6]:
        loc = ".".join(str(p) for p in err["loc"]) or "(корень)"
        lines.append(f"- поле `{loc}`: {err['msg']}")
    return "\n".join(lines)


def _openai_schema() -> dict:
    """JSON Schema для strict-режима OpenAI.

    Строится из Pydantic, но с поправками под требования strict:
    все поля обязательные, additionalProperties=false, никаких $ref/anyOf
    с default. Schema и Pydantic-модель обязаны совпадать — расхождение
    поймает слой 2 при валидации.
    """
    schema = Classification.model_json_schema()
    return _inline_and_strictify(schema, schema.get("$defs", {}))


def _inline_and_strictify(node: dict, defs: dict) -> dict:
    """Инлайнит $ref и приводит объекты к strict-виду."""
    if "$ref" in node:
        ref_name = node["$ref"].split("/")[-1]
        resolved = dict(defs[ref_name])
        resolved.pop("title", None)
        return _inline_and_strictify(resolved, defs)

    # strict-режим OpenAI не принимает ограничения значений (minLength, maximum и др.)
    # — их проверяет слой 2 (Pydantic) уже у нас.
    _UNSUPPORTED = {
        "$defs", "title", "default", "description",
        "minLength", "maxLength", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "pattern",
        "minItems", "maxItems", "format",
    }
    node = {k: v for k, v in node.items() if k not in _UNSUPPORTED}

    if node.get("type") == "object" or "properties" in node:
        props = {
            name: _inline_and_strictify(sub, defs)
            for name, sub in node.get("properties", {}).items()
        }
        node["type"] = "object"
        node["properties"] = props
        node["required"] = list(props.keys())  # strict требует все поля
        node["additionalProperties"] = False

    if "items" in node:
        node["items"] = _inline_and_strictify(node["items"], defs)

    # target_department: str | None -> anyOf[str, null]; strict это допускает
    if "anyOf" in node:
        node["anyOf"] = [_inline_and_strictify(sub, defs) for sub in node["anyOf"]]

    return node

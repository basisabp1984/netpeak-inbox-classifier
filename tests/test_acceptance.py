"""Приёмочные тесты — проверка соответствия ТЗ по пунктам.

Отличие от остальных тестов: здесь проверяется не «как написан код»,
а «выполнено ли требование заказчика». Каждый тест назван номером пункта ТЗ
и читает РЕАЛЬНЫЕ артефакты (output.json, report.md, репозиторий), а не моки.

Запуск: сначала `python -m src.main`, потом `pytest tests/test_acceptance.py`.
Если артефактов нет — тесты честно скипаются, а не притворяются пройденными.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
OUTPUT = ROOT / "output.json"
REPORT = ROOT / "report.md"
INPUT = ROOT / "input_requests.csv"

REQUIRED_FIELDS = {
    "category",
    "target_department",
    "priority",
    "short_summary",
    "requested_actions",
    "needs_clarification",
}

ALLOWED_CATEGORIES = {
    "автоматизація",
    "інтеграція",
    "звіт/аналітика",
    "баг/підтримка",
    "питання/консультація",
    "поза скоупом",
}

ALLOWED_PRIORITIES = {"low", "medium", "high"}


@pytest.fixture(scope="module")
def output() -> dict:
    if not OUTPUT.exists():
        pytest.skip("нет output.json — сначала запусти `python -m src.main`")
    return json.loads(OUTPUT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def report_text() -> str:
    if not REPORT.exists():
        pytest.skip("нет report.md — сначала запусти `python -m src.main`")
    return REPORT.read_text(encoding="utf-8")


# ---------------------------------------------------------------- пункт 1
# «Читає input_requests.csv»


def test_tz1_all_input_rows_present_in_output(output):
    """Каждая строка входного файла должна быть в результате. Без потерь."""
    import csv

    with INPUT.open(encoding="utf-8-sig", newline="") as f:
        input_ids = [row["id"] for row in csv.DictReader(f)]

    output_ids = [item["id"] for item in output["items"]]

    assert output_ids == input_ids, (
        f"Расхождение вход/выход. "
        f"Потеряны: {set(input_ids) - set(output_ids)}, "
        f"лишние: {set(output_ids) - set(input_ids)}"
    )


def test_tz1_raw_text_not_corrupted(output):
    """Кодировка: украинский текст должен дойти неискажённым."""
    texts = " ".join(item["raw_text"] for item in output["items"])
    assert "Ð" not in texts and "�" not in texts, "признаки битой кодировки в raw_text"
    assert re.search(r"[іїєґ]", texts), "украинские символы отсутствуют — подозрение на потерю кодировки"


# ---------------------------------------------------------------- пункт 2
# «Для кожного запиту через LLM визначає та витягує структуровані поля»


def test_tz2_every_ok_item_has_all_required_fields(output):
    ok_items = [i for i in output["items"] if i["status"] == "ok"]
    assert ok_items, "нет ни одной успешно классифицированной записи"

    for item in ok_items:
        cls = item.get("classification")
        assert cls is not None, f"{item['id']}: status=ok, но classification пустой"
        missing = REQUIRED_FIELDS - set(cls.keys())
        assert not missing, f"{item['id']}: нет обязательных полей ТЗ: {missing}"


def test_tz2_category_always_from_allowed_list(output):
    """Главная гарантия: выдуманная категория не может попасть в результат."""
    for item in output["items"]:
        if item["status"] != "ok":
            continue
        cat = item["classification"]["category"]
        assert cat in ALLOWED_CATEGORIES, f"{item['id']}: категория вне списка ТЗ: {cat!r}"


def test_tz2_priority_always_from_allowed_list(output):
    for item in output["items"]:
        if item["status"] != "ok":
            continue
        pri = item["classification"]["priority"]
        assert pri in ALLOWED_PRIORITIES, f"{item['id']}: приоритет вне списка ТЗ: {pri!r}"


def test_tz2_target_department_is_string_or_null(output):
    """ТЗ: «відділ-замовник (або null, якщо не зрозуміло)»."""
    for item in output["items"]:
        if item["status"] != "ok":
            continue
        dep = item["classification"]["target_department"]
        assert dep is None or (isinstance(dep, str) and dep.strip()), (
            f"{item['id']}: target_department должен быть непустой строкой или null, получено {dep!r}"
        )


def test_tz2_short_summary_is_one_sentence(output):
    """ТЗ: «суть одним реченням». Проверяем, что это не абзац."""
    for item in output["items"]:
        if item["status"] != "ok":
            continue
        s = item["classification"]["short_summary"]
        assert isinstance(s, str) and s.strip(), f"{item['id']}: пустой short_summary"
        assert len(s) <= 400, f"{item['id']}: short_summary слишком длинный ({len(s)} симв.)"
        # не больше двух точек-разделителей — грубая эвристика «одно предложение»
        sentences = [x for x in re.split(r"[.!?]+\s+", s.strip()) if x]
        assert len(sentences) <= 2, f"{item['id']}: похоже на несколько предложений: {s!r}"


def test_tz2_requested_actions_is_list_allowing_zero(output):
    """ТЗ: «список конкретних дій (може бути 0, 1 або кілька)»."""
    for item in output["items"]:
        if item["status"] != "ok":
            continue
        actions = item["classification"]["requested_actions"]
        assert isinstance(actions, list), f"{item['id']}: requested_actions не список"
        assert all(isinstance(a, str) and a.strip() for a in actions), (
            f"{item['id']}: пустые элементы в requested_actions"
        )


def test_tz2_zero_actions_case_actually_occurs(output):
    """Проверка, что пустой список — рабочий сценарий, а не мёртвая ветка.

    В данных есть REQ-008 («дякую») и REQ-004 (теоретический вопрос) —
    от них никаких действий не просят.
    """
    ok = [i for i in output["items"] if i["status"] == "ok"]
    with_zero = [i["id"] for i in ok if not i["classification"]["requested_actions"]]
    assert with_zero, "ни одной записи с 0 действий — подозрительно для этих данных"


def test_tz2_needs_clarification_is_bool(output):
    for item in output["items"]:
        if item["status"] != "ok":
            continue
        val = item["classification"]["needs_clarification"]
        assert isinstance(val, bool), f"{item['id']}: needs_clarification не bool, а {type(val).__name__}"


# ---------------------------------------------------------------- пункт 3
# «Валідує вивід LLM ... і коректно обробляє випадки невалідних даних»


def test_tz3_failed_items_keep_diagnostics(output):
    """Если сбои есть — запись обязана нести диагностику, а не быть пустой."""
    for item in output["items"]:
        if item["status"] == "failed":
            assert item["error"], f"{item['id']}: status=failed без текста ошибки"
            assert item["raw_text"], f"{item['id']}: потерян исходный текст"


def test_tz3_status_field_is_binary(output):
    for item in output["items"]:
        assert item["status"] in {"ok", "failed"}, f"{item['id']}: неизвестный status"


def test_tz3_meta_counters_match_reality(output):
    """meta не должна расходиться с фактическим содержимым items."""
    meta = output["meta"]
    items = output["items"]
    real_ok = sum(1 for i in items if i["status"] == "ok")
    real_failed = sum(1 for i in items if i["status"] == "failed")

    assert meta["total"] == len(items), "meta.total не совпадает с числом записей"
    assert meta["ok"] == real_ok, f"meta.ok={meta['ok']}, фактически {real_ok}"
    assert meta["failed"] == real_failed, f"meta.failed={meta['failed']}, фактически {real_failed}"
    assert meta["ok"] + meta["failed"] == meta["total"], "счётчики meta не сходятся"


# ---------------------------------------------------------------- пункт 4
# «Формує результат: output.json + звіт з агрегатами»


def test_tz4_output_json_is_valid_and_structured(output):
    assert "meta" in output and "items" in output
    assert isinstance(output["items"], list) and output["items"]


def test_tz4_report_has_category_aggregate(report_text):
    """ТЗ: «скільки запитів по кожній категорії»."""
    assert "Категорії" in report_text or "категорі" in report_text.lower()
    for cat in ALLOWED_CATEGORIES:
        assert cat in report_text, f"в отчёте нет категории {cat!r} (нужны все, включая нулевые)"


def test_tz4_report_has_priority_aggregate(report_text):
    """ТЗ: «по пріоритету»."""
    assert "Пріоритет" in report_text
    for pri in ALLOWED_PRIORITIES:
        assert pri in report_text, f"в отчёте нет приоритета {pri!r}"


def test_tz4_report_has_department_aggregate(report_text):
    """ТЗ: «по відділах»."""
    assert "Відділ" in report_text, "в отчёте нет разреза по отделам"


def test_tz4_report_lists_items_needing_clarification(output, report_text):
    """ТЗ: «і окремо — список тих, що потребують уточнення».

    Проверяем не наличие заголовка, а что в списке есть КАЖДЫЙ такой id.
    """
    need_ids = [
        i["id"]
        for i in output["items"]
        if i["status"] == "ok" and i["classification"]["needs_clarification"]
    ]
    assert "уточнення" in report_text, "в отчёте нет раздела про уточнение"

    # Границу секции определяем строго: от её заголовка до СЛЕДУЮЩЕГО заголовка.
    # Иначе id, упомянутый в любом разделе ниже (например «низька впевненість»),
    # зачтётся как присутствующий здесь — и тест пропустит реальную пропажу.
    match = re.search(
        r"^##\s*Потребують уточнення.*?$(.*?)(?=^##\s|\Z)",
        report_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match, "в отчёте нет отдельного раздела «Потребують уточнення»"
    section = match.group(1)

    for rid in need_ids:
        assert rid in section, (
            f"{rid} имеет needs_clarification=true в output.json, "
            f"но отсутствует в разделе отчёта «Потребують уточнення»"
        )

    # И обратная проверка: в разделе не должно быть лишних id
    listed = set(re.findall(r"REQ-\d+", section))
    assert listed == set(need_ids), (
        f"раздел отчёта не совпадает с данными: лишние {listed - set(need_ids)}, "
        f"отсутствуют {set(need_ids) - listed}"
    )


def test_tz4_report_counts_match_output(output, report_text):
    """Цифры в отчёте обязаны сходиться с output.json."""
    total = output["meta"]["total"]
    ok = output["meta"]["ok"]
    assert f"**{total}**" in report_text, f"в отчёте нет общего числа записей ({total})"
    assert f"**{ok}**" in report_text, f"в отчёте нет числа успешных ({ok})"


# ---------------------------------------------------------------- техрамки
# «Ключі не комітити», «Git-репозиторій з історією комітів»


def test_frame_no_secrets_in_git_history():
    """Ни один коммит не должен содержать ключ. Проверяем всю историю."""
    res = subprocess.run(
        ["git", "log", "-p", "--all"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if res.returncode != 0:
        pytest.skip("git-репозиторий недоступен")

    leaked = re.findall(r"sk-[A-Za-z0-9_\-]{20,}", res.stdout)
    assert not leaked, f"В истории git найдены похожие на ключи строки: {len(leaked)} шт."


def test_frame_env_file_is_ignored():
    res = subprocess.run(
        ["git", "check-ignore", ".env"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert res.returncode == 0, ".env НЕ игнорируется git — риск утечки ключа"


def test_frame_env_not_tracked():
    res = subprocess.run(
        ["git", "ls-files", ".env"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert not res.stdout.strip(), ".env отслеживается git — ключ попадёт в репозиторий"


def test_frame_commit_history_is_meaningful():
    """ТЗ: «Git-репозиторій з історією комітів» — не один initial commit."""
    res = subprocess.run(
        ["git", "log", "--oneline"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if res.returncode != 0:
        pytest.skip("git-репозиторий недоступен")

    commits = [c for c in res.stdout.strip().splitlines() if c]
    assert len(commits) >= 3, f"история из {len(commits)} коммитов — слишком бедная для ТЗ"


# ---------------------------------------------------------------- README


def test_readme_covers_all_three_required_blocks():
    """ТЗ прямо перечисляет три блока README."""
    readme = (ROOT / "README.md")
    assert readme.exists(), "нет README.md"
    text = readme.read_text(encoding="utf-8").lower()

    # 1) как запустить: зависимости, env, команда
    assert "requirements.txt" in text, "README: нет про зависимости"
    assert "openai_api_key" in text, "README: нет про env-переменные"
    assert "python -m src.main" in text, "README: нет команды запуска"

    # 2) где ломается / ограничения — все четыре темы из ТЗ
    for topic, needle in [
        ("невалидный вывод LLM", "невалідн"),
        ("большой объём", "обсяг"),
        ("недетерминизм", "детермін"),
        ("стоимость токенов", "вартіст"),
    ]:
        assert needle in text, f"README: не раскрыта тема «{topic}»"

    # 3) что сделал бы дальше
    assert "далі" in text, "README: нет блока «что сделал бы дальше»"

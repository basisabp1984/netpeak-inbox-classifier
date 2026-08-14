"""Сборка report.md — агрегаты по требованию ТЗ.

Отчёт считается по данным из output.json и ничего не запрашивает у LLM:
цифры должны сходиться с файлом результата, а не быть вторым мнением о нём.
"""

from __future__ import annotations

from collections import Counter

from .models import Category, Priority, RunResult

CATEGORY_ORDER = [c.value for c in Category]
PRIORITY_ORDER = [p.value for p in Priority]


def _table(header: tuple[str, str], rows: list[tuple[str, int]], total: int) -> list[str]:
    out = [f"| {header[0]} | {header[1]} | % |", "|---|---:|---:|"]
    for name, count in rows:
        share = f"{count / total * 100:.0f}%" if total else "—"
        out.append(f"| {name} | {count} | {share} |")
    return out


def build_report(result: RunResult) -> str:
    items = result.items
    ok = [i for i in items if i.status == "ok" and i.classification]
    failed = [i for i in items if i.status == "failed"]
    total = len(items)

    lines: list[str] = [
        "# Звіт по вхідних запитах",
        "",
        f"Оброблено **{total}** запитів. "
        f"Успішно класифіковано: **{len(ok)}**. Не вдалося: **{len(failed)}**.",
        "",
        f"Модель: `{result.meta.model}`, temperature `{result.meta.temperature}`, "
        f"версія промпту `{result.meta.prompt_version}`.",
        f"Згенеровано: {result.meta.generated_at}",
        "",
        "## Категорії",
        "",
    ]

    by_cat = Counter(i.classification.category.value for i in ok)
    lines += _table(("Категорія", "Запитів"), [(c, by_cat.get(c, 0)) for c in CATEGORY_ORDER], len(ok))

    lines += ["", "## Пріоритети", ""]
    by_pri = Counter(i.classification.priority.value for i in ok)
    lines += _table(("Пріоритет", "Запитів"), [(p, by_pri.get(p, 0)) for p in PRIORITY_ORDER], len(ok))

    lines += ["", "## Відділи-замовники", ""]
    by_dep = Counter(i.classification.target_department or "не визначено" for i in ok)
    dep_rows = sorted(by_dep.items(), key=lambda kv: (-kv[1], kv[0]))
    lines += _table(("Відділ", "Запитів"), dep_rows, len(ok))

    lines += ["", "## Канали", ""]
    by_ch = Counter(i.channel for i in items)
    lines += _table(("Канал", "Запитів"), sorted(by_ch.items()), total)

    # --- окремий список: потребують уточнення (вимога ТЗ) ---
    need = [i for i in ok if i.classification.needs_clarification]
    lines += ["", f"## Потребують уточнення — {len(need)}", ""]
    if not need:
        lines.append("_Немає._")
    for item in need:
        c = item.classification
        lines += [
            f"**{item.id}** ({item.channel}, {item.timestamp}) — _{c.category.value}_, "
            f"пріоритет {c.priority.value}",
            "",
            f"> {item.raw_text}",
            "",
            f"- Суть: {c.short_summary}",
        ]
        if c.clarification_questions:
            lines.append("- Що запитати:")
            lines += [f"  - {q}" for q in c.clarification_questions]
        lines.append("")

    # --- не задачі юніту ---
    not_ours = [i for i in ok if not i.classification.is_actionable]
    lines += [f"## Не потребують роботи юніту — {len(not_ours)}", ""]
    if not_ours:
        for item in not_ours:
            lines.append(f"- **{item.id}** — {item.classification.short_summary}")
    else:
        lines.append("_Немає._")
    lines.append("")

    # --- вероятные дубли ---
    dups = [i for i in items if i.possible_duplicate_of]
    lines += [f"## Ймовірні дублі — {len(dups)}", ""]
    if dups:
        lines.append("Визначено за лексичною схожістю текстів, без LLM. Потребує підтвердження людиною.")
        lines.append("")
        for item in dups:
            lines.append(f"- **{item.id}** схожий на **{item.possible_duplicate_of}**")
    else:
        lines.append("_Не знайдено._")
    lines.append("")

    # --- низкая уверенность модели ---
    low_conf = sorted(
        [i for i in ok if i.classification.confidence < 0.6],
        key=lambda i: i.classification.confidence,
    )
    lines += [f"## Низька впевненість моделі (<0.6) — {len(low_conf)}", ""]
    if low_conf:
        lines.append("Кандидати на перевірку людиною.")
        lines.append("")
        for item in low_conf:
            lines.append(
                f"- **{item.id}** — {item.classification.confidence:.2f} — "
                f"{item.classification.short_summary}"
            )
    else:
        lines.append("_Немає._")
    lines.append("")

    # --- сбои обработки ---
    lines += [f"## Помилки обробки — {len(failed)}", ""]
    if failed:
        lines.append("Записи збережені в `output.json` зі `status=\"failed\"` і сирою відповіддю моделі.")
        lines.append("")
        for item in failed:
            lines.append(f"- **{item.id}** ({item.attempts} спроб) — {item.error}")
    else:
        lines.append("_Немає — всі запити класифіковано._")
    lines.append("")

    return "\n".join(lines)

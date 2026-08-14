"""Тесты записи результата.

Появились после реального бага: в Docker пайплайн отработал полностью
(вызовы к API оплачены), а затем упал на записи — целевой папки `out/`
внутри контейнера не существовало, и весь результат пропал.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.digest import build_digest
from src.models import RunMeta, RunResult
from src.report import build_report
from tests.test_pipeline import _fake_for
from src.classify import process_all
from src.dedupe import mark_duplicates
from src.io_csv import read_requests
import src.main as main_module


@pytest.fixture(scope="module")
def result() -> RunResult:
    requests = read_requests("input_requests.csv")
    items = mark_duplicates(process_all(requests, _fake_for(requests), concurrency=2, progress=False))
    ok = sum(1 for i in items if i.status == "ok")
    return RunResult(
        meta=RunMeta(model="fake", temperature=0.0, total=len(items),
                     ok=ok, failed=len(items) - ok, prompt_version="test"),
        items=items,
    )


def test_writes_into_missing_directory(tmp_path, monkeypatch):
    """Путь в несуществующую папку — она должна создаться, а не уронить прогон."""
    requests = read_requests("input_requests.csv")
    fake = _fake_for(requests)
    monkeypatch.setattr(main_module, "Classifier", lambda **kw: fake)
    monkeypatch.chdir(tmp_path)

    src_csv = Path(__file__).parent.parent / "input_requests.csv"
    out = tmp_path / "deep" / "nested" / "output.json"
    rep = tmp_path / "deep" / "nested" / "report.md"

    code = main_module.main(
        ["--input", str(src_csv), "--output", str(out), "--report", str(rep), "--no-cache"]
    )

    assert out.exists(), "output.json не создан в несуществующей папке"
    assert rep.exists(), "report.md не создан"
    assert code in (0, 1)

    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["items"]) == 18


def test_bare_filename_still_works(tmp_path, monkeypatch):
    """Путь без директории (просто имя файла) не должен ломаться на mkdir."""
    requests = read_requests("input_requests.csv")
    fake = _fake_for(requests)
    monkeypatch.setattr(main_module, "Classifier", lambda **kw: fake)
    monkeypatch.chdir(tmp_path)

    src_csv = Path(__file__).parent.parent / "input_requests.csv"
    code = main_module.main(
        ["--input", str(src_csv), "--output", "out.json", "--report", "rep.md", "--no-cache"]
    )

    assert (tmp_path / "out.json").exists()
    assert code in (0, 1)


def test_digest_matches_report_numbers(result):
    """Дайджест и отчёт считаются из одного источника — цифры обязаны совпадать."""
    digest = build_digest(result)
    report = build_report(result)

    assert f"<b>{result.meta.total}</b>" in digest
    assert f"**{result.meta.total}**" in report

    need = [i for i in result.items if i.status == "ok" and i.classification.needs_clarification]
    if need:  # фейковый прогон может не дать таких записей — раздел тогда не выводится
        assert f"Потребують уточнення — {len(need)}" in digest
        assert f"Потребують уточнення — {len(need)}" in report


def test_digest_escapes_html(result):
    """Telegram parse_mode=HTML: угловые скобки в тексте не должны ломать разметку.

    Правим запись, которая гарантированно попадает в дайджест: в сводку
    выводятся только срочные, требующие уточнения и сбойные — остальные
    учитываются лишь в счётчиках.
    """
    from src.models import Priority

    item = next(i for i in result.items if i.status == "ok" and i.classification)
    item.classification.priority = Priority.HIGH
    item.classification.short_summary = "тест <script> & <b>жирний</b>"

    digest = build_digest(result)
    assert "&lt;script&gt;" in digest, "HTML в summary не экранирован — сломает разметку Telegram"
    assert "&amp;" in digest

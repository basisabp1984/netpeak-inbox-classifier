"""Тесты чтения CSV — в том числе кодировка, из-за которой всё и начиналось."""

from __future__ import annotations

import pytest

from src.io_csv import CsvContractError, read_requests

SAMPLE = "id,channel,timestamp,raw_text\r\nREQ-001,Slack,2026-06-08 09:14,\"Привіт! Треба звіт\"\r\n"


def _write(tmp_path, content: str, encoding: str = "utf-8", name: str = "in.csv"):
    p = tmp_path / name
    p.write_text(content, encoding=encoding, newline="")
    return p


def test_reads_utf8_without_bom(tmp_path):
    rs = read_requests(_write(tmp_path, SAMPLE))
    assert len(rs) == 1
    assert rs[0].raw_text == "Привіт! Треба звіт"


def test_reads_utf8_with_bom(tmp_path):
    """Файл, пересохранённый из Excel, получает BOM — не должен ломать первую колонку."""
    rs = read_requests(_write(tmp_path, SAMPLE, encoding="utf-8-sig"))
    assert rs[0].id == "REQ-001"


def test_multiline_quoted_text_survives(tmp_path):
    content = 'id,channel,timestamp,raw_text\r\nREQ-9,Email,2026-06-08 10:00,"перший рядок\nдругий рядок"\r\n'
    rs = read_requests(_write(tmp_path, content))
    assert len(rs) == 1
    assert "другий рядок" in rs[0].raw_text


def test_missing_column_raises(tmp_path):
    content = "id,channel,timestamp\r\nREQ-1,Slack,2026-06-08 09:00\r\n"
    with pytest.raises(CsvContractError, match="raw_text"):
        read_requests(_write(tmp_path, content))


def test_missing_file_raises(tmp_path):
    with pytest.raises(CsvContractError, match="не найден"):
        read_requests(tmp_path / "nope.csv")


def test_real_input_file_has_18_records():
    """Проверка на настоящих данных задания."""
    rs = read_requests("input_requests.csv")
    assert len(rs) == 18
    assert {r.channel for r in rs} == {"Slack", "Telegram", "Email"}

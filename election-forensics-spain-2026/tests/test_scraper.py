import asyncio

import httpx
import pytest
from tenacity import wait_none

from src.ingestion import scraper

PARTIES = ["PP", "PSOE"]


def test_parse_data_js() -> None:
    assert scraper.parse_data_js('window.DATA={"a":1};') == {"a": 1}
    with pytest.raises(ValueError):
        scraper.parse_data_js("var x = 1;")


def test_validate_sections_logs_and_skips_invalid(caplog: pytest.LogCaptureFixture) -> None:
    rows = [
        ["0100101001", 100, 80, 2, 3, [40, 35], [17000.0]],
        ["0100101002", -1, 80, 2, 3, [40, 35], None],  # censo negativo: inválido
        ["0100101004", 100, 99, 2, 3, [40, 35], None],  # suma incoherente: se conserva con alerta
        ["0100101003", 50, 80, 2, 3, [40, 35], None],  # censo superado: se conserva
    ]
    with caplog.at_level("ERROR"):
        valid, failed = scraper.validate_sections(rows, PARTIES)
    assert failed == 1
    assert "0100101002" in caplog.text
    assert [m.alerta_censo_superado for m in valid] == [False, False, True]
    assert [m.alerta_suma_incoherente for m in valid] == [False, True, False]


def test_get_text_retries_on_429_and_5xx() -> None:
    statuses = iter([429, 503, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return httpx.Response(status, text="ok")

    async def go() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            fast = scraper._get_text.retry_with(wait=wait_none())
            return await fast(client, "https://example.test/data.js")

    assert asyncio.run(go()) == "ok"

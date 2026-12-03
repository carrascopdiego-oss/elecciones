"""Extractor asíncrono de resultados electorales por sección censal.

La fuente (``data.js``) publica ``window.DATA = {...}`` con una fila por sección
censal: ``[cusec, censo, votantes, blancos, nulos, votos_por_partido[], renta[]]``.
No hay desglose por mesa, así que cada sección se modela como una mesa única
(``letra_mesa="U"``, ``codigo_mesa=cusec``).
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tqdm import tqdm

from src.config import (
    ELECTION_DATA_URL,
    MAX_CONCURRENT_REQUESTS,
    RAW_SNAPSHOT_PATH,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_MAX_ATTEMPTS,
    RETRY_WAIT_INITIAL_SECONDS,
    RETRY_WAIT_MAX_SECONDS,
    VALIDATED_MESAS_PATH,
)
from src.ingestion.schemas import MesaElectoralRaw

logger = logging.getLogger(__name__)

LETRA_SECCION_UNICA = "U"
RENTA_INDEX = 0  # "Renta neta media por persona"
JS_PREFIX = "window.DATA="


class RetryableHTTPError(Exception):
    """Respuesta HTTP 429 o 5xx que merece reintento con backoff."""


@retry(
    retry=retry_if_exception_type((RetryableHTTPError, httpx.TransportError)),
    wait=wait_exponential_jitter(initial=RETRY_WAIT_INITIAL_SECONDS, max=RETRY_WAIT_MAX_SECONDS),
    stop=stop_after_attempt(RETRY_MAX_ATTEMPTS),
    reraise=True,
)
async def _get_text(client: httpx.AsyncClient, url: str) -> str:
    response = await client.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    if response.status_code == 429 or response.status_code >= 500:
        raise RetryableHTTPError(f"HTTP {response.status_code} en {url}")
    response.raise_for_status()
    return response.text


async def fetch_text(client: httpx.AsyncClient, url: str, semaphore: asyncio.Semaphore) -> str:
    """Descarga ``url`` respetando el límite de concurrencia y con reintentos."""
    async with semaphore:
        return await _get_text(client, url)


async def fetch_many(urls: list[str], max_concurrent: int = MAX_CONCURRENT_REQUESTS) -> list[str]:
    """Descarga varias URLs con como máximo ``max_concurrent`` peticiones simultáneas."""
    semaphore = asyncio.Semaphore(max_concurrent)
    async with httpx.AsyncClient(follow_redirects=True) as client:
        return await asyncio.gather(*(fetch_text(client, u, semaphore) for u in urls))


def parse_data_js(text: str) -> dict[str, Any]:
    """Extrae el objeto JSON de ``window.DATA = {...};``."""
    body = text.strip()
    if not body.startswith(JS_PREFIX):
        raise ValueError("Formato inesperado: falta el prefijo 'window.DATA='")
    return json.loads(body.removeprefix(JS_PREFIX).rstrip(";"))


def section_to_mesa_payload(row: list[Any], party_ids: list[str]) -> dict[str, Any]:
    """Convierte una fila cruda de sección en el diccionario que espera ``MesaElectoralRaw``."""
    cusec, censo, votantes, blancos, nulos, votos, renta = row
    if len(votos) != len(party_ids):
        raise ValueError(f"{len(votos)} votos para {len(party_ids)} partidos")
    return {
        "codigo_mesa": cusec,
        "cusec": cusec,
        "letra_mesa": LETRA_SECCION_UNICA,
        "censo_electoral": censo,
        "votos_totales": votantes,
        "votos_validos": sum(votos) + blancos,
        "votos_nulos": nulos,
        "votos_blanco": blancos,
        "renta_media": renta[RENTA_INDEX] if renta else None,
        "votos_partidos": dict(zip(party_ids, votos, strict=True)),
    }


def validate_sections(
    rows: list[list[Any]], party_ids: list[str]
) -> tuple[list[MesaElectoralRaw], int]:
    """Valida cada fila; los registros inválidos se registran en el log y se descartan."""
    valid: list[MesaElectoralRaw] = []
    failed = 0
    for row in tqdm(rows, desc="Validando secciones", unit="sec"):
        try:
            valid.append(MesaElectoralRaw(**section_to_mesa_payload(row, party_ids)))
        except (ValidationError, ValueError, TypeError) as exc:
            failed += 1
            logger.error("Registro inválido %s: %s", row[0] if row else "?", exc)
    return valid, failed


def mesas_to_frame(mesas: list[MesaElectoralRaw]) -> pd.DataFrame:
    """Aplana los modelos a un DataFrame con una columna ``votos_<PARTIDO>`` por partido."""
    records = []
    for mesa in mesas:
        record = mesa.model_dump(exclude={"votos_partidos"})
        record.update({f"votos_{k}": v for k, v in mesa.votos_partidos.items()})
        records.append(record)
    return pd.DataFrame.from_records(records)


def save_raw_snapshot(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


async def run(
    url: str = ELECTION_DATA_URL,
    raw_path: Path = RAW_SNAPSHOT_PATH,
    output_path: Path = VALIDATED_MESAS_PATH,
) -> pd.DataFrame:
    """Descarga, guarda el snapshot crudo, valida y escribe el Parquet."""
    logger.info("Descargando %s", url)
    (text,) = await fetch_many([url])
    data = parse_data_js(text)
    save_raw_snapshot(data, raw_path)
    logger.info("Snapshot crudo guardado en %s", raw_path)

    party_ids = [p["id"] for p in data["parties"]]
    mesas, failed = validate_sections(data["secs"], party_ids)
    frame = mesas_to_frame(mesas)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
    logger.info("%d registros válidos, %d descartados -> %s", len(frame), failed, output_path)
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=ELECTION_DATA_URL)
    parser.add_argument("--raw-path", type=Path, default=RAW_SNAPSHOT_PATH)
    parser.add_argument("--output", type=Path, default=VALIDATED_MESAS_PATH)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    asyncio.run(run(args.url, args.raw_path, args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())

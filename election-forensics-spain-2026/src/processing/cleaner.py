"""Limpieza y feature engineering a nivel de sección censal (CUSEC)."""

import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_SECTIONS_PATH,
    SMALL_SECTION_CENSUS_THRESHOLD,
    TOP_PARTIES_N,
    VALIDATED_MESAS_PATH,
)

logger = logging.getLogger(__name__)

CUSEC_LENGTH = 10
PARTY_PREFIX = "votos_"
# Columnas de votos que no son un partido (mismo prefijo que ``votos_<PARTIDO>``).
NON_PARTY_VOTE_COLUMNS = frozenset(
    {"votos_totales", "votos_validos", "votos_nulos", "votos_blanco", "votos_partidos"}
)
# "OTROS" ya es un agregado de la fuente: no compite por el top N.
AGGREGATE_PARTIES = frozenset({"OTROS"})
REQUIRED_COLUMNS = frozenset(
    {"cusec", "censo_electoral", "votos_totales", "votos_validos", "votos_nulos", "votos_blanco"}
)
DROPPED_MESA_COLUMNS = ["codigo_mesa", "letra_mesa"]


def normalize_cusec(value: object) -> str:
    """Devuelve el CUSEC como 10 dígitos, recuperando ceros a la izquierda perdidos."""
    digits = re.sub(r"\D", "", str(value))
    if not digits or len(digits) > CUSEC_LENGTH:
        raise ValueError(f"Invalid CUSEC: {value!r}")
    return digits.zfill(CUSEC_LENGTH)


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Cociente elemento a elemento; devuelve NaN donde el denominador es 0 o nulo."""
    num = numerator.astype(float)
    den = denominator.astype(float)
    return pd.Series(np.where(den > 0, num / den.where(den > 0), np.nan), index=num.index)


def party_columns(frame: pd.DataFrame) -> list[str]:
    """Columnas ``votos_<PARTIDO>`` presentes en el frame."""
    return [
        c for c in frame.columns if c.startswith(PARTY_PREFIX) and c not in NON_PARTY_VOTE_COLUMNS
    ]


def top_parties(frame: pd.DataFrame, n: int = TOP_PARTIES_N) -> list[str]:
    """Los ``n`` partidos con más votos sumados en toda España, de mayor a menor."""
    candidates = [
        c for c in party_columns(frame) if c.removeprefix(PARTY_PREFIX) not in AGGREGATE_PARTIES
    ]
    totals = frame[candidates].sum().sort_values(ascending=False)
    return [c.removeprefix(PARTY_PREFIX) for c in totals.head(n).index]


def clean_sections(frame: pd.DataFrame, n_top_parties: int = TOP_PARTIES_N) -> pd.DataFrame:
    """Convierte la tabla validada en un dataset limpio, una fila por sección censal.

    Los porcentajes ``pct_<PARTIDO>`` se expresan sobre ``votos_validos`` (0-100). Los
    votos en blanco forman parte de los válidos pero no de ningún partido, por lo que
    ``pct_*`` + ``pct_otros`` + porcentaje de blancos suma 100.
    """
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

    df = frame.drop(columns=DROPPED_MESA_COLUMNS, errors="ignore").copy()

    valid_cusec = df["cusec"].map(_try_normalize_cusec)
    invalid = valid_cusec.isna()
    if invalid.any():
        logger.error("Descartadas %d filas con CUSEC inválido", int(invalid.sum()))
    df = df.loc[~invalid].copy()
    df["cusec"] = valid_cusec[~invalid]

    duplicated = df["cusec"].duplicated(keep="first")
    if duplicated.any():
        logger.error("Descartadas %d filas con CUSEC duplicado", int(duplicated.sum()))
        df = df.loc[~duplicated]

    df["cod_provincia"] = df["cusec"].str[:2]
    df["cod_municipio"] = df["cusec"].str[:5]

    df["tasa_participacion"] = safe_ratio(df["votos_totales"], df["censo_electoral"])
    df["tasa_nulos"] = safe_ratio(df["votos_nulos"], df["votos_totales"])
    df["tasa_blancos"] = safe_ratio(df["votos_blanco"], df["votos_validos"])

    top = top_parties(df, n_top_parties)
    for party in top:
        df[f"pct_{party}"] = 100 * safe_ratio(df[f"{PARTY_PREFIX}{party}"], df["votos_validos"])
    other_cols = [c for c in party_columns(df) if c.removeprefix(PARTY_PREFIX) not in top]
    df["pct_otros"] = 100 * safe_ratio(df[other_cols].sum(axis=1), df["votos_validos"])

    df["es_seccion_pequena"] = df["censo_electoral"] < SMALL_SECTION_CENSUS_THRESHOLD
    df["renta_missing"] = df["renta_media"].isna() if "renta_media" in df else True

    return df.sort_values("cusec").reset_index(drop=True)


def _try_normalize_cusec(value: object) -> str | float:
    try:
        return normalize_cusec(value)
    except ValueError:
        return np.nan


def summarize(frame: pd.DataFrame, top: list[str]) -> str:
    """Resumen legible: top de partidos, participación y renta."""
    lines = [f"Secciones: {len(frame):,}", f"Top {len(top)} partidos: {', '.join(top)}"]
    for party in top:
        total = int(frame[f"{PARTY_PREFIX}{party}"].sum())
        lines.append(f"  {party}: {total:,} votos")
    lines.append(
        f"Secciones pequeñas (censo < {SMALL_SECTION_CENSUS_THRESHOLD}): "
        f"{int(frame['es_seccion_pequena'].sum()):,}"
    )
    lines.append(f"Secciones sin renta: {int(frame['renta_missing'].sum()):,}")
    stats = frame[["tasa_participacion", "tasa_nulos", "tasa_blancos", "renta_media"]].describe()
    lines.append(stats.loc[["mean", "std", "min", "50%", "max"]].round(4).to_string())
    return "\n".join(lines)


def run(
    input_path: Path = VALIDATED_MESAS_PATH, output_path: Path = CLEAN_SECTIONS_PATH
) -> pd.DataFrame:
    """Lee el Parquet validado, limpia y guarda ``secciones_limpias.parquet``."""
    cleaned = clean_sections(pd.read_parquet(input_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(output_path, index=False)
    logger.info("Guardadas %d secciones en %s", len(cleaned), output_path)
    print(summarize(cleaned, [c.removeprefix("pct_") for c in cleaned if _is_top_pct(c)]))
    return cleaned


def _is_top_pct(column: str) -> bool:
    return column.startswith("pct_") and column != "pct_otros"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
    sys.exit(0)

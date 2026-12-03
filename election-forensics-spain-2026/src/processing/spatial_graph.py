"""Cruce geoespacial de secciones censales con la cartografía del INE y variables de rezago."""

import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal import io as pysal_io
from libpysal.weights import Queen, W, lag_spatial

from src.config import (
    CLEAN_SECTIONS_PATH,
    QUEEN_WEIGHTS_PATH,
    SECTIONS_SHAPEFILE_DIR,
    SHAPEFILE_CUSEC_COLUMN,
    SHAPEFILE_MUNICIPALITY_COLUMN,
    SPATIAL_CRS,
    SPATIAL_SECTIONS_PATH,
)
from src.processing.cleaner import normalize_cusec

logger = logging.getLogger(__name__)

LOG_SAMPLE_SIZE = 10
RENTA_COLUMN = "renta_media"
BASE_LAG_COLUMNS = ["tasa_participacion", "renta_media"]
NON_PARTY_PCT_COLUMNS = frozenset({"pct_otros"})


def find_shapefile(directory: Path = SECTIONS_SHAPEFILE_DIR) -> Path:
    """Localiza el único ``.shp`` bajo ``directory`` (búsqueda recursiva)."""
    candidates = sorted(directory.rglob("*.shp"))
    if not candidates:
        raise FileNotFoundError(f"No se encontró ningún .shp en {directory}")
    if len(candidates) > 1:
        raise ValueError(f"Hay varios .shp en {directory}: {[c.name for c in candidates]}")
    return candidates[0]


def read_ine_sections(path: Path | None = None, crs: str = SPATIAL_CRS) -> gpd.GeoDataFrame:
    """Lee el shapefile del INE, normaliza ``cusec`` a 10 dígitos y reproyecta a ``crs``."""
    path = path or find_shapefile()
    sections = gpd.read_file(path)
    if sections.crs is None:
        raise ValueError(f"El shapefile {path} no declara CRS")
    if SHAPEFILE_CUSEC_COLUMN not in sections.columns:
        raise ValueError(f"Falta la columna {SHAPEFILE_CUSEC_COLUMN!r} en {path}")

    sections = sections.rename(
        columns={
            SHAPEFILE_CUSEC_COLUMN: "cusec",
            SHAPEFILE_MUNICIPALITY_COLUMN: "nombre_municipio",
        }
    )
    sections["cusec"] = sections["cusec"].map(normalize_cusec)
    sections = sections[["cusec", "nombre_municipio", "geometry"]].to_crs(crs)

    duplicated = sections["cusec"].duplicated(keep="first")
    if duplicated.any():
        logger.warning("Geometrías con CUSEC duplicado descartadas: %d", int(duplicated.sum()))
        sections = sections.loc[~duplicated]

    invalid = ~sections.geometry.is_valid
    if invalid.any():
        logger.warning("Reparando %d geometrías inválidas", int(invalid.sum()))
        sections.loc[invalid, "geometry"] = sections.loc[invalid, "geometry"].make_valid()
    return sections.reset_index(drop=True)


def merge_with_geometry(
    data: pd.DataFrame, sections: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Cruza datos y geometrías por ``cusec``.

    Returns:
        Tupla ``(cruzado, datos_sin_geometria, geometrias_sin_datos)``. Solo las secciones
        presentes en ambos lados forman parte de ``cruzado``.
    """
    merged = data.merge(sections, on="cusec", how="outer", indicator=True)
    both = merged["_merge"] == "both"
    no_geometry = merged.loc[merged["_merge"] == "left_only", data.columns]
    no_data = merged.loc[merged["_merge"] == "right_only", ["cusec", "nombre_municipio"]]

    logger.info(
        "Cruce por CUSEC: %d exactos | %d de datos sin geometría | %d geometrías sin datos",
        int(both.sum()),
        len(no_geometry),
        len(no_data),
    )
    if len(no_geometry):
        by_province = no_geometry["cusec"].str[:2].value_counts().to_dict()
        logger.warning(
            "Secciones sin geometría por provincia: %s | ejemplos: %s",
            by_province,
            no_geometry["cusec"].head(LOG_SAMPLE_SIZE).tolist(),
        )
    if len(no_data):
        logger.warning(
            "Geometrías sin datos electorales: %s", no_data["cusec"].head(LOG_SAMPLE_SIZE).tolist()
        )

    joined = merged.loc[both].drop(columns="_merge")
    result = gpd.GeoDataFrame(joined, geometry="geometry", crs=sections.crs)
    return result.sort_values("cusec").reset_index(drop=True), no_geometry, no_data


def build_queen_weights(sections: gpd.GeoDataFrame) -> W:
    """Pesos de contigüidad Reina con normalización por filas; registra las islas."""
    weights = Queen.from_dataframe(sections, ids="cusec", use_index=False)
    islands = list(weights.islands)
    if islands:
        names = sections.set_index("cusec").loc[islands, "nombre_municipio"]
        logger.warning(
            "%d islas (sin vecinos): %s",
            len(islands),
            [f"{cusec} ({name})" for cusec, name in names.head(LOG_SAMPLE_SIZE).items()],
        )
    weights.transform = "r"
    logger.info(
        "Pesos Queen: n=%d, vecinos medios=%.2f, islas=%d",
        weights.n,
        weights.mean_neighbors,
        len(islands),
    )
    return weights


def neighbor_mean(weights: W, values: pd.Series) -> pd.Series:
    """Media de los vecinos ignorando nulos mediante ``lag_spatial``.

    Devuelve NaN para las islas y para secciones cuyos vecinos son todos nulos.
    """
    observed = values.notna().to_numpy(dtype=float)
    numerator = lag_spatial(weights, values.fillna(0.0).to_numpy(dtype=float))
    denominator = lag_spatial(weights, observed)
    with np.errstate(invalid="ignore", divide="ignore"):
        lagged = np.where(denominator > 0, numerator / denominator, np.nan)
    return pd.Series(lagged, index=values.index)


def impute_renta(sections: gpd.GeoDataFrame, weights: W) -> gpd.GeoDataFrame:
    """Imputa ``renta_media`` nula con la media vecinal; si no hay, con la mediana provincial."""
    result = sections.copy()
    result["renta_media_original"] = result[RENTA_COLUMN]
    missing = result[RENTA_COLUMN].isna()

    from_neighbors = neighbor_mean(weights, result[RENTA_COLUMN])
    result[RENTA_COLUMN] = result[RENTA_COLUMN].fillna(from_neighbors)
    still_missing = result[RENTA_COLUMN].isna()

    province_median = result.groupby("cod_provincia")["renta_media_original"].transform("median")
    result[RENTA_COLUMN] = result[RENTA_COLUMN].fillna(province_median)

    logger.info(
        "Renta nula: %d | imputada por vecinos: %d | por mediana provincial: %d | sin imputar: %d",
        int(missing.sum()),
        int((missing & ~still_missing).sum()),
        int((still_missing & result[RENTA_COLUMN].notna()).sum()),
        int(result[RENTA_COLUMN].isna().sum()),
    )
    return result


def add_spatial_lags(sections: gpd.GeoDataFrame, weights: W) -> gpd.GeoDataFrame:
    """Añade ``lag_<variable>`` (media ponderada de vecinos) para las variables clave."""
    result = sections.copy()
    pct_columns = [
        c for c in result.columns if c.startswith("pct_") and c not in NON_PARTY_PCT_COLUMNS
    ]
    for column in [*BASE_LAG_COLUMNS, *pct_columns]:
        result[f"lag_{column}"] = neighbor_mean(weights, result[column])
    return result


def save_weights(weights: W, path: Path = QUEEN_WEIGHTS_PATH) -> None:
    """Guarda la estructura de vecindad en formato GAL (no almacena la estandarización)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = pysal_io.open(str(path), "w")
    try:
        handle.write(weights)
    finally:
        handle.close()


def run(
    input_path: Path = CLEAN_SECTIONS_PATH,
    output_path: Path = SPATIAL_SECTIONS_PATH,
    weights_path: Path = QUEEN_WEIGHTS_PATH,
    shapefile: Path | None = None,
) -> gpd.GeoDataFrame:
    """Pipeline completo: cruce, pesos Queen, imputación de renta y rezagos espaciales."""
    data = pd.read_parquet(input_path)
    data["cusec"] = data["cusec"].map(normalize_cusec)
    sections = read_ine_sections(shapefile)

    merged, _, _ = merge_with_geometry(data, sections)
    weights = build_queen_weights(merged)
    spatial = add_spatial_lags(impute_renta(merged, weights), weights)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    spatial.to_parquet(output_path)
    save_weights(weights, weights_path)
    logger.info("Guardados %s y %s", output_path, weights_path)
    return spatial


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    run()
    sys.exit(0)

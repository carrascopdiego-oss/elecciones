"""Local Moran's I (LISA) para detectar secciones censales atípicas frente a sus vecinas."""

import logging
import sys
from pathlib import Path

import esda
import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal import io as pysal_io
from libpysal.weights import W, w_subset
from statsmodels.stats.multitest import multipletests

from src.config import (
    FDR_ALPHA,
    LISA_PERMUTATIONS,
    LISA_RESULTS_PATH,
    LISA_SEED,
    QUEEN_WEIGHTS_PATH,
    SPATIAL_SECTIONS_PATH,
)

logger = logging.getLogger(__name__)

DISCORDANT_QUADRANTS = (2, 4)  # 2 = Low-High, 4 = High-Low
BASE_VARIABLES = ["tasa_participacion", "tasa_nulos"]
NON_PARTY_PCT_COLUMNS = frozenset({"pct_otros"})
LOG_SAMPLE_SIZE = 10


def read_weights(path: Path = QUEEN_WEIGHTS_PATH) -> W:
    """Carga el GAL con ids como texto y aplica normalización por filas."""
    handle = pysal_io.open(str(path), "r")
    try:
        weights = handle.read()
    finally:
        handle.close()
    weights.transform = "r"
    return weights


def lisa_variables(frame: pd.DataFrame) -> list[str]:
    """``tasa_participacion``, ``tasa_nulos`` y ``pct_<PARTIDO>`` de los partidos principales."""
    pct = [c for c in frame.columns if c.startswith("pct_") and c not in NON_PARTY_PCT_COLUMNS]
    return [*BASE_VARIABLES, *pct]


def drop_islands(weights: W, ids: list[str]) -> tuple[W, list[str]]:
    """Restringe ``weights`` a ``ids`` eliminando iterativamente las secciones sin vecinos.

    Quitar una isla nunca crea otras (no es vecina de nadie), pero restringir a un
    subconjunto sí puede aislar secciones, de ahí el bucle.

    Returns:
        Pesos re-normalizados por filas y los ids excluidos por quedar aisladas.
    """
    kept = list(ids)
    excluded: list[str] = []
    while True:
        subset = w_subset(weights, kept, silence_warnings=True)
        islands = list(subset.islands)
        if not islands:
            subset.transform = "r"
            return subset, excluded
        excluded.extend(islands)
        island_set = set(islands)
        kept = [i for i in kept if i not in island_set]


def local_moran(values: pd.Series, weights: W) -> pd.DataFrame:
    """Local Moran's I para ``values`` (indexada por cusec) sobre ``weights`` sin islas."""
    aligned = values.loc[weights.id_order]
    moran = esda.Moran_Local(
        aligned.to_numpy(dtype=float),
        weights,
        permutations=LISA_PERMUTATIONS,
        seed=LISA_SEED,
        keep_simulations=False,
    )
    return pd.DataFrame(
        {"Is": moran.Is, "q": moran.q.astype(int), "p_sim": moran.p_sim}, index=aligned.index
    )


def analyze_variable(
    frame: pd.DataFrame, weights: W, variable: str, alpha: float = FDR_ALPHA
) -> pd.DataFrame:
    """Calcula LISA, p-valores FDR y el flag de outlier para una variable.

    Solo se analizan las secciones con valor no nulo y con al menos un vecino también
    analizable. Devuelve columnas ``lisa_Is_``, ``lisa_q_``, ``lisa_p_sim_``,
    ``lisa_p_fdr_`` y ``outlier_lisa_`` (sufijo ``<variable>``), indexadas por cusec.
    """
    series = frame[variable]
    candidates = [i for i in weights.id_order if pd.notna(series.loc[i])]
    sub_weights, isolated = drop_islands(weights, candidates)
    if isolated:
        logger.warning("%s: %d secciones aisladas tras excluir nulos", variable, len(isolated))

    result = local_moran(series, sub_weights)
    result["p_fdr"] = multipletests(result["p_sim"].to_numpy(), alpha=alpha, method="fdr_bh")[1]
    result["outlier"] = (
        (result["p_fdr"] < alpha)
        & result["q"].isin(DISCORDANT_QUADRANTS)
        & ~frame.loc[result.index, "es_seccion_pequena"].astype(bool)
    )
    return result.rename(
        columns={
            "Is": f"lisa_Is_{variable}",
            "q": f"lisa_q_{variable}",
            "p_sim": f"lisa_p_sim_{variable}",
            "p_fdr": f"lisa_p_fdr_{variable}",
            "outlier": f"outlier_lisa_{variable}",
        }
    )


def run_lisa(
    spatial: gpd.GeoDataFrame, weights: W, variables: list[str] | None = None
) -> gpd.GeoDataFrame:
    """Enriquece ``spatial`` con los resultados LISA de cada variable."""
    frame = spatial.set_index("cusec", drop=False)
    missing_ids = set(frame.index).symmetric_difference(weights.id_order)
    if missing_ids:
        raise ValueError(f"Los ids de datos y pesos no coinciden ({len(missing_ids)} diferencias)")

    islands = list(weights.islands)
    if islands:
        logger.warning(
            "Excluidas %d secciones sin vecinos: %s", len(islands), islands[:LOG_SAMPLE_SIZE]
        )
    connected_ids = [i for i in weights.id_order if i not in set(islands)]
    connected, _ = drop_islands(weights, connected_ids)

    outputs = []
    for variable in variables or lisa_variables(frame):
        outputs.append(analyze_variable(frame, connected, variable))
        logger.info(
            "%s: %d outliers", variable, int(outputs[-1][f"outlier_lisa_{variable}"].sum())
        )

    enriched = frame.join(pd.concat(outputs, axis=1))
    outlier_columns = [c for c in enriched.columns if c.startswith("outlier_lisa_")]
    enriched[outlier_columns] = enriched[outlier_columns].fillna(False).astype(bool)
    return gpd.GeoDataFrame(enriched.reset_index(drop=True), geometry="geometry", crs=spatial.crs)


def summarize_outliers(results: pd.DataFrame) -> str:
    """Tabla de outliers significativos por provincia y variable, con totales."""
    columns = [c for c in results.columns if c.startswith("outlier_lisa_")]
    counts = results.groupby("cod_provincia")[columns].sum().astype(int)
    counts.columns = [c.removeprefix("outlier_lisa_") for c in columns]
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    totals = counts.sum().rename("TOTAL")
    shown = counts[counts.sum(axis=1) > 0]
    table = pd.concat([totals.to_frame().T, shown])
    return f"Outliers LISA (p_fdr<{FDR_ALPHA}, quadrantes LH/HL, sin secciones pequeñas)\n" + (
        table.to_string()
    )


def run(
    input_path: Path = SPATIAL_SECTIONS_PATH,
    weights_path: Path = QUEEN_WEIGHTS_PATH,
    output_path: Path = LISA_RESULTS_PATH,
) -> gpd.GeoDataFrame:
    spatial = gpd.read_parquet(input_path)
    results = run_lisa(spatial, read_weights(weights_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(output_path)
    logger.info("Guardado %s", output_path)
    print(summarize_outliers(results))
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    run()
    sys.exit(0)

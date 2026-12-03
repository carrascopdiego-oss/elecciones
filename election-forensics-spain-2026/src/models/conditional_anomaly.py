"""Anomalías condicionales con regresión cuantílica fuera de muestra.

Para cada variable objetivo se estima un intervalo de predicción del 95 % (cuantiles
0,025 y 0,975) a partir de la renta, el tamaño y los rezagos espaciales. Una sección es
anómala en esa variable si su valor real cae fuera del intervalo; el exceso relativo mide
cuánto, en unidades del ancho del intervalo (estrecho en secciones grandes y predecibles).
"""

import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict

from src.config import (
    CV_FOLDS,
    FORENSIC_CANDIDATES_PATH,
    LISA_RESULTS_PATH,
    LISA_SEED,
    MIN_INTERVAL_WIDTH,
    PARTY_NATIONAL_SHARE_MIN,
    PARTY_PROVINCIAL_SHARE_MIN,
    QUANTILES,
    QUEEN_WEIGHTS_PATH,
    TOP_ANOMALIES_N,
    TOP_ANOMALIES_PATH,
)
from src.models.spatial_lisa import read_weights
from src.processing.cleaner import safe_ratio
from src.processing.spatial_graph import neighbor_mean

logger = logging.getLogger(__name__)

RATE_TARGETS = ["tasa_participacion", "tasa_nulos"]
GROUP_COLUMN = "cod_provincia"
VOTE_PREFIX = "votos_"
# Columnas votos_* que no son un partido; "OTROS" ya está recogido en ``pct_otros``.
NON_PARTY_VOTE_COLUMNS = frozenset(
    {"votos_totales", "votos_validos", "votos_nulos", "votos_blanco", "votos_OTROS"}
)
PCT_SCALE = 100.0  # los pct_* están en 0-100, las tasas en 0-1
TOP_COLUMNS = [
    "cusec",
    "nombre_municipio",
    "cod_provincia",
    "censo_electoral",
    "renta_media",
    "anomaly_score_global",
    "num_anomalias_q95",
    "principal_anomalia",
    "valor_real",
    "intervalo_95_esperado",
]


DOMAIN_MIN_MEAN_PCT = 1.0
MIN_DOMAIN_PROVINCES = 2  # la CV por provincia necesita al menos 2 grupos


def interval_floor(target: str) -> float:
    """Ancho mínimo del intervalo, en las unidades del objetivo (tasas 0-1, pct 0-100)."""
    return MIN_INTERVAL_WIDTH * (PCT_SCALE if target.startswith("pct_") else 1.0)


def pct_targets(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("pct_")]


def relevant_parties(
    frame: pd.DataFrame,
    national_min: float = PARTY_NATIONAL_SHARE_MIN,
    provincial_min: float = PARTY_PROVINCIAL_SHARE_MIN,
) -> list[str]:
    """Partidos con columna ``votos_<P>`` y sin ``pct_<P>`` que son relevantes.

    Lo son si suman al menos ``national_min`` del voto válido nacional o al menos
    ``provincial_min`` en alguna provincia.
    """
    existing = {c.removeprefix("pct_") for c in pct_targets(frame)}
    candidates = [
        c
        for c in frame.columns
        if c.startswith(VOTE_PREFIX)
        and c not in NON_PARTY_VOTE_COLUMNS
        and c.removeprefix(VOTE_PREFIX) not in existing
    ]
    if not candidates:
        return []
    national = frame[candidates].sum() / frame["votos_validos"].sum()
    by_province = frame.groupby(GROUP_COLUMN)[[*candidates, "votos_validos"]].sum()
    provincial = by_province[candidates].div(by_province["votos_validos"], axis=0).max()
    keep = (national >= national_min) | (provincial >= provincial_min)
    return [c.removeprefix(VOTE_PREFIX) for c in candidates if keep[c]]


def add_party_features(frame: pd.DataFrame, weights) -> pd.DataFrame:
    """Añade ``pct_<P>`` de partidos relevantes y ``lag_pct_<P>`` donde falte.

    Los rezagos se calculan con ``weights`` (Queen, normalizado por filas); ``frame``
    debe estar indexada por ``cusec`` en el orden ``weights.id_order``.
    """
    result = frame.copy()
    for party in relevant_parties(result):
        result[f"pct_{party}"] = PCT_SCALE * safe_ratio(
            result[f"{VOTE_PREFIX}{party}"], result["votos_validos"]
        )
        logger.info("Añadido objetivo pct_%s", party)
    for column in pct_targets(result):
        if f"lag_{column}" not in result:
            result[f"lag_{column}"] = neighbor_mean(weights, result[column])
    return result


def drop_islands(frame: pd.DataFrame) -> pd.DataFrame:
    """Quita las secciones sin vecinos (rezagos espaciales nulos)."""
    islands = frame["lag_tasa_participacion"].isna()
    if islands.any():
        logger.warning(
            "Excluidas %d islas: %s", int(islands.sum()), frame.loc[islands, "cusec"].tolist()
        )
    return frame.loc[~islands].copy()


def select_targets(frame: pd.DataFrame) -> list[str]:
    return [*RATE_TARGETS, *pct_targets(frame)]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Renta, tamaño del censo y rezagos espaciales; nunca la variable objetivo sin rezago."""
    features = pd.DataFrame(index=frame.index)
    features["renta_media"] = frame["renta_media"]
    features["log_censo"] = np.log1p(frame["censo_electoral"])
    features["lag_renta_media"] = frame["lag_renta_media"]
    features["lag_tasa_participacion"] = frame["lag_tasa_participacion"]
    for column in frame.columns:
        if column.startswith("lag_pct_"):
            features[column] = frame[column]
    return features


def balanced_group_folds(
    target: pd.Series, groups: pd.Series, n_folds: int = CV_FOLDS
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds por provincia que reparten entre folds las provincias con más masa del objetivo.

    ``GroupKFold`` equilibra solo el número de secciones y puede dejar todas las provincias
    de un partido regional (p. ej. Navarra, Álava y Bizkaia para Bildu) en el mismo fold, de
    modo que el modelo nunca vería ese partido en entrenamiento. Aquí las provincias se
    ordenan por la suma del objetivo y se reparten en zigzag; cada provincia sigue entera en
    un único fold, así que no hay fuga entre provincias.
    """
    mass = target.abs().groupby(groups).sum().sort_values(ascending=False)
    cycle = [*range(n_folds), *range(n_folds - 1, -1, -1)]
    fold_of = {g: cycle[i % len(cycle)] for i, g in enumerate(mass.index)}
    fold = groups.map(fold_of).to_numpy()
    positions = np.arange(len(groups))
    return [(positions[fold != k], positions[fold == k]) for k in range(n_folds)]


def quantile_predictions(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    quantiles: tuple[float, float, float] = QUANTILES,
    n_folds: int = CV_FOLDS,
) -> pd.DataFrame:
    """Cuantiles fuera de muestra con folds por provincia (ver ``balanced_group_folds``), sin cruces.

    Devuelve ``pred_q025``, ``pred_q50`` y ``pred_q975`` (NaN donde el objetivo es nulo),
    ordenados fila a fila para garantizar ``q025 <= q50 <= q975``.
    """
    observed = target.notna()
    x, y, g = features.loc[observed], target.loc[observed], groups.loc[observed]
    cv = balanced_group_folds(y, g, n_folds)
    columns = []
    for quantile in quantiles:
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            learning_rate=0.05,
            max_iter=200,
            random_state=LISA_SEED,
        )
        columns.append(cross_val_predict(model, x, y, cv=cv, n_jobs=-1))

    ordered = np.sort(np.column_stack(columns), axis=1)
    result = pd.DataFrame(np.nan, index=target.index, columns=["pred_q025", "pred_q50", "pred_q975"])
    result.loc[observed] = ordered
    return result


def target_domain(frame: pd.DataFrame, target: str, min_mean_pct: float = DOMAIN_MIN_MEAN_PCT) -> pd.Series:
    """Secciones donde tiene sentido modelar el objetivo.

    Las tasas y los partidos nacionales se modelan en toda España. Un partido regional (CC,
    Bildu, BNG...) solo en las provincias donde su media por sección supera ``min_mean_pct``
    puntos: fuera de ahí el modelo aprende "siempre 0" y cualquier voto parece una anomalía.
    """
    if not target.startswith("pct_"):
        return pd.Series(True, index=frame.index)
    province_mean = frame.groupby(GROUP_COLUMN)[target].transform("mean")
    return province_mean >= min_mean_pct


def anomaly_metrics(real: pd.Series, bounds: pd.DataFrame, floor: float) -> pd.DataFrame:
    """``anomalia_q95`` y ``exceso_relativo`` frente al intervalo [q025, q975]."""
    lower, upper = bounds["pred_q025"], bounds["pred_q975"]
    outside = np.maximum(np.maximum(lower - real, real - upper), 0.0)
    width = np.maximum(upper - lower, floor)
    excess = outside / width
    flag = real.notna() & bounds["pred_q025"].notna() & ((real < lower) | (real > upper))
    return pd.DataFrame({"anomalia_q95": flag, "exceso_relativo": excess})


def add_conditional_anomalies(
    frame: pd.DataFrame,
    targets: list[str] | None = None,
    weights: dict[str, float] | None = None,
    n_folds: int = CV_FOLDS,
) -> pd.DataFrame:
    """Añade cuantiles, anomalía, exceso relativo por objetivo y el score global.

    ``anomaly_score_global`` es el máximo ponderado de ``exceso_relativo`` entre objetivos
    (peso 1 por defecto): una sola desviación grande no se diluye entre muchas variables.
    ``num_anomalias_q95`` cuenta en cuántos objetivos la sección sale del intervalo.
    """
    result = frame.copy()
    targets = targets or select_targets(result)
    features = build_features(result)
    parts: dict[str, pd.Series] = {}
    skipped: list[str] = []

    for target in targets:
        domain = target_domain(result, target)
        real = result[target].where(domain)
        folds = min(n_folds, result.loc[domain, GROUP_COLUMN].nunique())
        if folds < MIN_DOMAIN_PROVINCES:
            logger.warning("%s descartado: solo %d provincia(s) en su dominio", target, folds)
            skipped.append(target)
            continue
        bounds = quantile_predictions(features, real, result[GROUP_COLUMN], n_folds=folds)
        metrics = anomaly_metrics(real, bounds, interval_floor(target))
        inside = (~metrics["anomalia_q95"])[real.notna()].mean()
        logger.info(
            "%s: cobertura del intervalo 95%% = %.1f%% (%d secciones, %d folds)",
            target, 100 * inside, int(real.notna().sum()), folds,
        )

        for name in bounds:
            parts[f"{name}_{target}"] = bounds[name]
        parts[f"anomalia_q95_{target}"] = metrics["anomalia_q95"]
        parts[f"exceso_relativo_{target}"] = metrics["exceso_relativo"]

    targets = [t for t in targets if t not in skipped]
    result = pd.concat([result, pd.DataFrame(parts)], axis=1)
    excess = result[[f"exceso_relativo_{t}" for t in targets]]
    excess.columns = targets
    weighted = excess * pd.Series({t: (weights or {}).get(t, 1.0) for t in targets})

    result["anomaly_score_global"] = weighted.max(axis=1, skipna=True)
    result["num_anomalias_q95"] = result[[f"anomalia_q95_{t}" for t in targets]].sum(axis=1)
    result["principal_anomalia"] = weighted.fillna(-1.0).idxmax(axis=1).where(
        result["anomaly_score_global"].notna()
    )
    return result


def top_anomalies(results: pd.DataFrame, n: int = TOP_ANOMALIES_N) -> pd.DataFrame:
    """Top ``n`` secciones no pequeñas por score, con la variable más desviada."""
    ranked = results.loc[~results["es_seccion_pequena"].astype(bool)].nlargest(
        n, "anomaly_score_global"
    )
    main = ranked["principal_anomalia"]
    top = ranked.copy()
    top["valor_real"] = [ranked.loc[i, main[i]] for i in ranked.index]
    top["intervalo_95_esperado"] = [
        f"[{ranked.loc[i, f'pred_q025_{main[i]}']:.4f}, {ranked.loc[i, f'pred_q975_{main[i]}']:.4f}]"
        for i in ranked.index
    ]
    return top[[c for c in TOP_COLUMNS if c in top.columns]].reset_index(drop=True)


def run(
    input_path: Path = LISA_RESULTS_PATH,
    weights_path: Path = QUEEN_WEIGHTS_PATH,
    output_path: Path = FORENSIC_CANDIDATES_PATH,
    top_path: Path = TOP_ANOMALIES_PATH,
) -> pd.DataFrame:
    spatial = gpd.read_parquet(input_path).drop(columns="geometry")
    weights = read_weights(weights_path)
    frame = pd.DataFrame(spatial).set_index("cusec", drop=False).loc[weights.id_order]

    frame = drop_islands(add_party_features(frame, weights))
    targets = select_targets(frame)
    logger.info("%d objetivos: %s", len(targets), targets)

    results = add_conditional_anomalies(frame, targets).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(output_path, index=False)

    top = top_anomalies(results)
    top.to_csv(top_path, index=False)
    logger.info("Guardados %s y %s", output_path, top_path)
    print(top.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    run()
    sys.exit(0)

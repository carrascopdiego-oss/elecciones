from pathlib import Path

import geopandas as gpd
import numpy as np
from esda.moran import Moran_Local
from libpysal.weights import W
from sklearn.ensemble import IsolationForest


def local_moran_scores(
    frame: gpd.GeoDataFrame,
    value_column: str,
    weights: W,
    permutations: int = 999,
) -> np.ndarray:
    values = frame[value_column].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Moran's I input contains missing or non-finite values")
    local = Moran_Local(values, weights, permutations=permutations)
    return local.p_sim


def isolation_forest_scores(
    frame: gpd.GeoDataFrame,
    feature_columns: list[str],
    contamination: float = "auto",
) -> np.ndarray:
    features = frame[feature_columns].to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("Isolation Forest input contains missing or non-finite values")
    model = IsolationForest(contamination=contamination, random_state=42)
    return -model.fit(features).score_samples(features)


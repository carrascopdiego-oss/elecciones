import numpy as np
import pandas as pd
import pytest

from src.models.conditional_anomaly import (
    add_conditional_anomalies,
    anomaly_metrics,
    balanced_group_folds,
    drop_islands,
    quantile_predictions,
    relevant_parties,
    target_domain,
    top_anomalies,
)


def synthetic_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    renta = rng.normal(15000, 3000, n)
    lag_renta = renta + rng.normal(0, 500, n)
    lag_part = rng.uniform(0.6, 0.9, n)
    lag_pp = rng.uniform(10, 50, n)
    frame = pd.DataFrame(
        {
            "cusec": [f"{i:010d}" for i in range(n)],
            "cod_provincia": np.repeat(["01", "02", "03", "04", "05", "06"], n // 6),
            "censo_electoral": rng.integers(200, 1500, n),
            "renta_media": renta,
            "lag_renta_media": lag_renta,
            "lag_tasa_participacion": lag_part,
            "lag_pct_PP": lag_pp,
            "tasa_participacion": lag_part + rng.normal(0, 0.02, n),
            "pct_PP": lag_pp + rng.normal(0, 2, n),
            "es_seccion_pequena": False,
        }
    )
    return frame


def test_balanced_folds_partition_and_keep_groups_whole():
    groups = pd.Series(["a", "a", "b", "b", "c", "c", "d", "d"])
    target = pd.Series([9, 9, 8, 8, 1, 1, 0, 0])
    folds = balanced_group_folds(target, groups, n_folds=2)
    test_sets = [set(test) for _, test in folds]
    assert set().union(*test_sets) == set(range(8))
    assert not test_sets[0] & test_sets[1]
    for train, test in folds:
        assert not set(groups.iloc[train]) & set(groups.iloc[test])
    # las dos provincias con más masa quedan en folds distintos
    assert set(groups.iloc[list(test_sets[0])]) >= {"a"}
    assert "b" in set(groups.iloc[list(test_sets[1])])


def test_quantiles_never_cross():
    frame = synthetic_frame()
    features = frame[["renta_media", "lag_renta_media", "lag_tasa_participacion", "lag_pct_PP"]]
    bounds = quantile_predictions(features, frame["pct_PP"], frame["cod_provincia"], n_folds=3)
    assert (bounds["pred_q025"] <= bounds["pred_q50"]).all()
    assert (bounds["pred_q50"] <= bounds["pred_q975"]).all()


def test_anomaly_metrics_excess_and_floor():
    real = pd.Series([0.5, 1.5, 0.0, 3.0])
    bounds = pd.DataFrame(
        {"pred_q025": [0.0, 0.0, 1.0, 1.0], "pred_q975": [1.0, 1.0, 1.0, 1.0]}
    )
    out = anomaly_metrics(real, bounds, floor=0.5)
    assert out["anomalia_q95"].tolist() == [False, True, True, True]
    # dentro -> 0; 0.5 por encima de ancho 1 -> 0.5; ancho 0 usa el suelo 0.5
    assert out["exceso_relativo"].tolist() == pytest.approx([0.0, 0.5, 2.0, 4.0])


def test_anomaly_metrics_nan_is_not_flagged():
    bounds = pd.DataFrame({"pred_q025": [np.nan], "pred_q975": [np.nan]})
    out = anomaly_metrics(pd.Series([0.5]), bounds, floor=0.1)
    assert not out["anomalia_q95"].iloc[0]


def test_score_detects_injected_anomaly_and_counts():
    frame = synthetic_frame()
    frame.loc[10, "tasa_participacion"] = 0.05
    frame.loc[10, "pct_PP"] = 99.0
    result = add_conditional_anomalies(frame, ["tasa_participacion", "pct_PP"], n_folds=3)
    assert result["anomaly_score_global"].idxmax() == 10
    assert result.loc[10, "num_anomalias_q95"] == 2
    assert result.loc[10, "principal_anomalia"] in {"tasa_participacion", "pct_PP"}
    excess = result.loc[10, ["exceso_relativo_tasa_participacion", "exceso_relativo_pct_PP"]]
    assert result.loc[10, "anomaly_score_global"] == pytest.approx(excess.max())


def test_target_domain_restricts_regional_parties():
    frame = pd.DataFrame(
        {"cod_provincia": ["a", "a", "b", "b"], "pct_BILDU": [20.0, 30.0, 0.0, 0.1]}
    )
    assert target_domain(frame, "pct_BILDU").tolist() == [True, True, False, False]
    assert target_domain(frame, "tasa_nulos").all()


def test_relevant_parties_thresholds():
    frame = pd.DataFrame(
        {
            "cod_provincia": ["a", "a", "b", "b"],
            "votos_validos": [1000, 1000, 1000, 1000],
            "votos_PP": [100, 100, 100, 100],
            "pct_PP": [10.0] * 4,
            "votos_NACIONAL": [5, 5, 5, 5],
            "votos_REGIONAL": [0, 0, 100, 100],
            "votos_MINUSCULO": [0, 1, 0, 0],
        }
    )
    assert relevant_parties(frame) == ["NACIONAL", "REGIONAL"]


def test_drop_islands_and_top_exclude_small_sections():
    frame = pd.DataFrame(
        {"cusec": ["1", "2"], "lag_tasa_participacion": [np.nan, 0.8]}
    )
    assert drop_islands(frame)["cusec"].tolist() == ["2"]

    results = pd.DataFrame(
        {
            "cusec": ["a", "b", "c"],
            "es_seccion_pequena": [True, False, False],
            "anomaly_score_global": [9.0, 3.0, 5.0],
            "principal_anomalia": ["pct_PP"] * 3,
            "pct_PP": [1.0, 2.0, 3.0],
            "pred_q025_pct_PP": [0.0] * 3,
            "pred_q975_pct_PP": [0.5] * 3,
        }
    )
    top = top_anomalies(results, n=2)
    assert top["cusec"].tolist() == ["c", "b"]
    assert top["valor_real"].tolist() == [3.0, 2.0]
    assert top["intervalo_95_esperado"].iloc[0] == "[0.0000, 0.5000]"

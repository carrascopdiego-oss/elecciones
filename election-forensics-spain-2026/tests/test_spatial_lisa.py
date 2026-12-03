import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen
from shapely.geometry import box

from src.models import spatial_lisa as lisa


def _grid(n: int = 10) -> gpd.GeoDataFrame:
    cells = [(r, c) for r in range(n) for c in range(n)]
    values = np.full(len(cells), 10.0)
    values[len(cells) // 2 + n // 2] = 90.0  # pico aislado rodeado de valores bajos (High-Low)
    frame = gpd.GeoDataFrame(
        {
            "cusec": [f"{i:010d}" for i in range(len(cells))],
            "cod_provincia": "01",
            "tasa_participacion": values,
            "es_seccion_pequena": False,
        },
        geometry=[box(c, r, c + 1, r + 1) for r, c in cells],
        crs="EPSG:25830",
    )
    return frame


def _weights(frame: gpd.GeoDataFrame) -> Queen:
    weights = Queen.from_dataframe(frame, ids="cusec", use_index=False, silence_warnings=True)
    weights.transform = "r"
    return weights


def test_drop_islands_removes_sections_left_without_neighbors() -> None:
    frame = _grid(3)
    weights = _weights(frame)
    # Dejando solo una esquina y la celda opuesta, ambas quedan sin vecinos
    ids = [frame["cusec"][0], frame["cusec"][8]]
    subset, excluded = lisa.drop_islands(weights, ids)
    assert sorted(excluded) == sorted(ids)
    assert subset.n == 0


def test_spike_is_flagged_as_high_low_outlier_unless_small_section() -> None:
    frame = _grid()
    spike_id = frame["cusec"][55]
    weights = _weights(frame)

    result = lisa.run_lisa(frame, weights, ["tasa_participacion"]).set_index("cusec")
    assert result.loc[spike_id, "lisa_q_tasa_participacion"] == 4
    assert result.loc[spike_id, "outlier_lisa_tasa_participacion"]

    frame["es_seccion_pequena"] = frame["cusec"] == spike_id
    small = lisa.run_lisa(frame, weights, ["tasa_participacion"]).set_index("cusec")
    assert not small.loc[spike_id, "outlier_lisa_tasa_participacion"]


def test_nulls_are_excluded_and_never_flagged() -> None:
    frame = _grid()
    frame.loc[0, "tasa_participacion"] = np.nan
    result = lisa.run_lisa(frame, _weights(frame), ["tasa_participacion"])
    first = result.iloc[0]
    assert pd.isna(first["lisa_Is_tasa_participacion"])
    assert first["outlier_lisa_tasa_participacion"] is np.False_ or not first[
        "outlier_lisa_tasa_participacion"
    ]


def test_summary_counts_outliers_by_province() -> None:
    frame = _grid()
    summary = lisa.summarize_outliers(lisa.run_lisa(frame, _weights(frame), ["tasa_participacion"]))
    assert "TOTAL" in summary and "01" in summary

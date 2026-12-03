import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from src.processing import spatial_graph as sg


def _sections() -> gpd.GeoDataFrame:
    # Tres cuadrados contiguos en la provincia 01 y uno aislado en la 02
    frame = pd.DataFrame(
        {
            "cusec": ["0100101001", "0100101002", "0100101003", "0200101001"],
            "nombre_municipio": ["a", "a", "a", "b"],
            "cod_provincia": ["01", "01", "01", "02"],
            "renta_media": [10.0, np.nan, 30.0, np.nan],
            "tasa_participacion": [0.5, 0.6, 0.7, 0.8],
        }
    )
    geometry = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(2, 0, 3, 1), box(10, 10, 11, 11)]
    return gpd.GeoDataFrame(frame, geometry=geometry, crs="EPSG:25830")


def test_merge_reports_unmatched_on_both_sides() -> None:
    sections = _sections()[["cusec", "nombre_municipio", "geometry"]]
    data = pd.DataFrame({"cusec": ["0100101001", "9999999999"], "x": [1, 2]})
    merged, no_geometry, no_data = sg.merge_with_geometry(data, sections)
    assert merged["cusec"].tolist() == ["0100101001"]
    assert no_geometry["cusec"].tolist() == ["9999999999"]
    assert len(no_data) == 3


def test_queen_weights_are_row_standardized_and_islands_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        weights = sg.build_queen_weights(_sections())
    assert weights.islands == ["0200101001"]
    assert "0200101001" in caplog.text
    assert sorted(weights.neighbors["0100101002"]) == ["0100101001", "0100101003"]
    assert sum(weights.weights["0100101002"]) == pytest.approx(1.0)


def test_impute_renta_uses_neighbors_then_province_median() -> None:
    sections = _sections()
    sections.loc[3, "renta_media"] = np.nan
    weights = sg.build_queen_weights(sections)
    # La isla (prov. 02) no tiene vecinos ni mediana provincial: sigue nula.
    result = sg.impute_renta(sections, weights)
    assert result.loc[1, "renta_media"] == pytest.approx(20.0)
    assert np.isnan(result.loc[3, "renta_media"])

    sections.loc[3, "renta_media"] = 5.0
    sections.loc[2, "renta_media"] = np.nan
    sections.loc[1, "renta_media"] = np.nan
    result = sg.impute_renta(sections, sg.build_queen_weights(sections))
    # Sección 3 solo tiene un vecino nulo -> mediana provincial de la 01 (=10)
    assert result.loc[2, "renta_media"] == pytest.approx(10.0)


def test_spatial_lags_ignore_nulls_and_mark_islands_nan() -> None:
    sections = _sections()
    sections["pct_PP"] = [10.0, 20.0, 30.0, 40.0]
    weights = sg.build_queen_weights(sections)
    result = sg.add_spatial_lags(sections, weights)
    assert result.loc[1, "lag_tasa_participacion"] == pytest.approx(0.6)
    assert result.loc[1, "lag_pct_PP"] == pytest.approx(20.0)
    assert np.isnan(result.loc[3, "lag_pct_PP"])

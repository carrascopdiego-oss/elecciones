import numpy as np
import pandas as pd
import pytest

from src.processing.cleaner import clean_sections, normalize_cusec, safe_ratio


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "codigo_mesa": ["a", "b", "c"],
            "letra_mesa": ["U", "U", "U"],
            "cusec": ["2807901001", "100101001", "4600101001"],
            "censo_electoral": [100, 1000, 0],
            "votos_totales": [80, 800, 0],
            "votos_validos": [76, 790, 0],
            "votos_nulos": [4, 10, 0],
            "votos_blanco": [6, 40, 0],
            "renta_media": [15000.0, None, 20000.0],
            "votos_A": [40, 400, 0],
            "votos_B": [20, 200, 0],
            "votos_C": [10, 100, 0],
            "votos_OTROS": [0, 50, 0],
        }
    )


def test_normalize_cusec_pads_leading_zeros_and_strips_separators() -> None:
    assert normalize_cusec("28079-01-001") == "2807901001"
    assert normalize_cusec(100101001) == "0100101001"


@pytest.mark.parametrize("value", ["invalid", "", "12345678901"])
def test_normalize_cusec_rejects_invalid_code(value: str) -> None:
    with pytest.raises(ValueError):
        normalize_cusec(value)


def test_safe_ratio_returns_nan_on_zero_denominator() -> None:
    result = safe_ratio(pd.Series([1, 2]), pd.Series([0, 4]))
    assert np.isnan(result[0]) and result[1] == 0.5


def test_clean_sections_features_and_flags() -> None:
    result = clean_sections(_frame(), n_top_parties=2).set_index("cusec")

    assert {"codigo_mesa", "letra_mesa"}.isdisjoint(result.columns)
    assert result.loc["0100101001", "cod_provincia"] == "01"
    assert result.loc["0100101001", "cod_municipio"] == "01001"
    assert result.loc["2807901001", "tasa_participacion"] == pytest.approx(0.8)
    assert result.loc["2807901001", "tasa_nulos"] == pytest.approx(0.05)
    assert result.loc["2807901001", "tasa_blancos"] == pytest.approx(6 / 76)
    # Top 2 = A y B; C y OTROS se agrupan en pct_otros
    assert result.loc["2807901001", "pct_A"] == pytest.approx(100 * 40 / 76)
    assert result.loc["2807901001", "pct_otros"] == pytest.approx(100 * 10 / 76)
    assert "pct_C" not in result and "pct_OTROS" not in result
    assert not result.loc["0100101001", "es_seccion_pequena"]
    assert result.loc["2807901001", "es_seccion_pequena"]
    assert result.loc["0100101001", "renta_missing"]
    assert np.isnan(result.loc["4600101001", "tasa_participacion"])


def test_clean_sections_drops_invalid_and_duplicate_cusec() -> None:
    frame = pd.concat([_frame(), _frame().iloc[[0]].assign(cusec="bad")], ignore_index=True)
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    assert len(clean_sections(frame)) == 3

import pytest
from pydantic import ValidationError

from src.ingestion.schemas import ElectionRecord, MesaElectoralRaw


def test_election_record_accepts_valid_data() -> None:
    record = ElectionRecord(
        cusec="2807901001",
        mesa="A",
        censados=100,
        votos_emitidos=80,
        votos_validos=75,
    )
    assert record.cusec == "2807901001"


def test_election_record_rejects_valid_votes_over_turnout() -> None:
    with pytest.raises(ValidationError):
        ElectionRecord(
            cusec="2807901001",
            mesa="A",
            censados=100,
            votos_emitidos=80,
            votos_validos=81,
        )



def _mesa(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "codigo_mesa": "2807901001A",
        "cusec": "2807901001",
        "letra_mesa": "A",
        "censo_electoral": 100,
        "votos_totales": 80,
        "votos_validos": 78,
        "votos_nulos": 2,
        "votos_blanco": 3,
        "votos_partidos": {"PP": 40, "PSOE": 35},
    }
    return base | overrides


def test_mesa_raw_valid_without_alert() -> None:
    mesa = MesaElectoralRaw(**_mesa())
    assert mesa.alerta_censo_superado is False
    assert mesa.renta_media is None


def test_mesa_raw_flags_census_exceeded_without_raising() -> None:
    mesa = MesaElectoralRaw(**_mesa(censo_electoral=50))
    assert mesa.alerta_censo_superado is True


def test_mesa_raw_flags_inconsistent_totals_without_raising() -> None:
    mesa = MesaElectoralRaw(**_mesa(votos_nulos=5))
    assert mesa.alerta_suma_incoherente is True
    assert MesaElectoralRaw(**_mesa()).alerta_suma_incoherente is False


def test_mesa_raw_recomputes_alerts_ignoring_input() -> None:
    mesa = MesaElectoralRaw(**_mesa(alerta_suma_incoherente=True, alerta_censo_superado=True))
    assert mesa.alerta_suma_incoherente is False
    assert mesa.alerta_censo_superado is False


def test_mesa_raw_coerces_numeric_strings_and_ignores_extra_fields() -> None:
    mesa = MesaElectoralRaw(**_mesa(censo_electoral="100", votos_totales="80", campo_extra="x"))
    assert mesa.censo_electoral == 100
    assert mesa.votos_totales == 80
    assert not hasattr(mesa, "campo_extra")


def test_mesa_raw_rejects_bad_cusec() -> None:
    with pytest.raises(ValidationError):
        MesaElectoralRaw(**_mesa(cusec="28079A1001"))

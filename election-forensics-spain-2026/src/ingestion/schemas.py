from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MesaElectoralRaw(BaseModel):
    """Resultado crudo de una mesa electoral tal como se scrapea.

    El modelo es tolerante: ignora campos extra y admite coerción segura de
    strings numéricos. Las incoherencias NO lanzan excepción, se marcan en
    ``alerta_suma_incoherente`` (``votos_validos + votos_nulos != votos_totales``)
    y ``alerta_censo_superado`` para conservar el acta y poder auditarla como
    posible error de transcripción o anomalía.

    Attributes:
        codigo_mesa: Identificador de la mesa tal como lo publica la fuente.
        cusec: Código de sección censal INE (provincia+municipio+distrito+sección), 10 dígitos.
        letra_mesa: Letra de la mesa dentro de la sección (p. ej. "A", "B").
        censo_electoral: Electores censados en la mesa.
        votos_totales: Votos emitidos (válidos + nulos).
        votos_validos: Votos válidos (incluye los votos en blanco).
        votos_nulos: Votos nulos.
        votos_blanco: Votos en blanco.
        renta_media: Renta media de la sección, si se conoce.
        votos_partidos: Votos por candidatura, indexados por nombre/siglas.
        alerta_censo_superado: Calculado; ``True`` si ``votos_totales > censo_electoral``.
        alerta_suma_incoherente: Calculado; ``True`` si
            ``votos_validos + votos_nulos != votos_totales``.
    """

    model_config = ConfigDict(extra="ignore", strict=False)

    codigo_mesa: str = Field(min_length=1)
    cusec: str = Field(pattern=r"^[0-9]{10}$")
    letra_mesa: str = Field(min_length=1)
    censo_electoral: int = Field(ge=0)
    votos_totales: int = Field(ge=0)
    votos_validos: int = Field(ge=0)
    votos_nulos: int = Field(ge=0)
    votos_blanco: int = Field(ge=0)
    renta_media: float | None = None
    votos_partidos: dict[str, int] = Field(default_factory=dict)
    alerta_censo_superado: bool = False
    alerta_suma_incoherente: bool = False

    @model_validator(mode="after")
    def compute_alerts(self) -> Self:
        """Recalcula las alertas de suma incoherente y de censo superado sin lanzar errores."""
        self.alerta_suma_incoherente = self.votos_validos + self.votos_nulos != self.votos_totales
        self.alerta_censo_superado = self.votos_totales > self.censo_electoral
        return self


class ElectionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    cusec: str = Field(min_length=10, max_length=10)
    mesa: str = Field(min_length=1)
    censados: int = Field(ge=0)
    votos_emitidos: int = Field(ge=0)
    votos_validos: int = Field(ge=0)

    @field_validator("cusec")
    @classmethod
    def validate_cusec(cls, value: str) -> str:
        if not value.isdigit():
            raise ValueError("CUSEC must contain exactly 10 digits")
        return value

    @field_validator("votos_validos")
    @classmethod
    def validate_totals(cls, value: int, info) -> int:
        if "votos_emitidos" in info.data and value > info.data["votos_emitidos"]:
            raise ValueError("valid votes cannot exceed votes cast")
        return value


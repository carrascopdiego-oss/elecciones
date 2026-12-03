# Election Forensics Spain 2026

Proyecto reproducible para evaluar la calidad y consistencia de datos electorales españoles mediante análisis estadístico, pruebas dentro de sección censal y anomalías espaciales.

## Objetivo

Combinar datos oficiales de escrutinio y cartografía censal del INE para detectar patrones atípicos sin asumir fraude. Los resultados deben interpretarse como señales que requieren revisión de actas y contexto local.

## Metodología

1. **Ingesta:** descarga asíncrona controlada por rate-limit y validación estricta.
2. **Calidad:** revisión de nulos, censos, totales de mesa y actas atípicas.
3. **Intra-sección:** comparación Mesa A vs Mesa B y corrección por descubrimientos falsos.
4. **Espacial:** matriz de adyacencia CUSEC, Moran's I local y detección multivariante.

## Inicio rápido

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
jupyter lab
```

## Datos

- `data/raw`: datos crudos scrapeados. Nunca se modifica y está excluido de Git.
- `data/external`: cartografía oficial del INE; el shapefile se distribuye como ZIP para respetar el límite de tamaño de archivos de GitHub.
- `data/interim`: datos normalizados intermedios en Parquet.
- `data/processed`: matrices espaciales, scores y tablas finales.

## Estructura

El código fuente se organiza en `ingestion`, `processing` y `models`. Los cuadernos de `notebooks/` realizan el análisis exploratorio y documentan los hallazgos.

## Criterio científico

Una anomalía estadística no constituye por sí sola una irregularidad electoral. Las conclusiones deben conservar trazabilidad al dato original, documentar supuestos y someterse a revisión humana.


# SynthX Stats Research

Análisis estadístico riguroso de índices sintéticos (Weltrade / Deriv) para determinar si existe estructura explotable más allá de un proceso de ruido puro, antes de diseñar cualquier estrategia de trading.

## Pregunta de investigación

Los índices sintéticos son generados algorítmicamente, por lo que los indicadores técnicos tradicionales (diseñados para mercados reales con información fundamental, sentimiento y microestructura) pueden estar completamente sesgados o ser irrelevantes.

**¿Existe alguna ventaja estadística medible en estos instrumentos, y de qué tipo (direccional, volatilidad, regímenes), o se comportan como ruido puro (random walk)?**

## Metodología

El análisis se realiza por instrumento y timeframe de forma independiente, en fases secuenciales donde cada fase determina si la siguiente tiene sentido aplicarla.

### Fase 0 — Caracterización del proceso (en curso)

**Bloque A — Eficiencia / aleatoriedad**
- ADF test (precio y retornos)
- Runs test sobre signos de retornos
- Variance Ratio test (Lo-MacKinlay), lags 5 y 20
- Hurst exponent

**Bloque B — Estructura en volatilidad**
- Ljung-Box sobre retornos al cuadrado/absolutos
- ARCH-LM test
- GARCH(1,1) si hay evidencia de clustering

**Bloque C — Regímenes**
- CUSUM / changepoint detection sobre media y varianza
- Rolling ADF/KPSS (estacionariedad por ventanas)
- Análisis espectral (FFT) sobre volatilidad

### Fase 0b — Modelado de regímenes (condicional)
HMM sobre volatilidad/retornos absolutos, ejecutado **solo si** Fase 0 Bloque C muestra evidencia de regímenes detectables.

## Estructura del repo

```
synthx-stats-research/
├── data/               # CSVs crudos (gitignored)
├── scripts/            # scripts de análisis por bloque
├── results/            # resultados procesados (CSV/JSON)
├── notebooks/          # exploración y visualización
└── requirements.txt
```

## Formato de datos

Archivos `{Symbol}_{ID}{Timeframe}.csv`, exportados de MetaTrader 5: UTF-16 LE, sin header, columnas `datetime, open, high, low, close, volume, spread`, frecuencia OHLC.

## Stack

Python 3.11, pandas, numpy, statsmodels, arch (GARCH), scipy.

## Estado actual

- [x] Definición de metodología y batería de tests Fase 0
- [ ] Bloque A — corrida sobre todos los símbolos/timeframes disponibles
- [ ] Bloque B
- [ ] Bloque C
- [ ] Fase 0b (condicional)

## Contexto

Este proyecto forma parte de una transición profesional desde ingeniería de control/automatización industrial hacia roles de AI/ML, combinando experiencia en procesamiento de señales con análisis estadístico aplicado a series de tiempo financieras.

## Estado actual

- [x] Fase 0 — Análisis estadístico completo (Bloques A, B, C + HMM)
- [x] Fase 1 — Backtesting walk-forward (Sharpe 4.3–5.3)
- [x] Análisis de robustez (5 tests, 6/6 checks)
- [x] Bot demo MT5 — SwitchX 1800 M5
- [ ] Validación en cuenta demo (en curso)
- [ ] Fase 2 — Live trading cuenta real
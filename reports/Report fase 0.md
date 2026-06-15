# Reporte Fase 0 — Análisis Estadístico de Índices Sintéticos Weltrade
**Proyecto:** SynthX Stats Research  
**Fecha:** Junio 2026  
**Instrumentos analizados:** 21 índices sintéticos × 5 timeframes = 105 combinaciones  
**Familias:** FX Vol, GainX, PainX, SwitchX, TrendX

---

## 1. Pregunta de investigación

¿Existe ventaja estadística medible en los índices sintéticos de Weltrade, y de qué tipo (direccional, volatilidad, regímenes), o se comportan como ruido puro (random walk)?

---

## 2. Metodología

El análisis se ejecutó en 4 bloques secuenciales donde cada bloque condiciona la ejecución del siguiente:

| Bloque | Tests aplicados | Propósito |
|---|---|---|
| A | ADF, Runs Test, Variance Ratio, Hurst | Eficiencia / aleatoriedad |
| B | ARCH-LM, Ljung-Box absolutos, GARCH(1,1), rolling volatility | Estructura en volatilidad |
| C | CUSUM, Rolling ADF, PELT changepoints, FFT, regímenes | Detección de regímenes |
| 0b | HMM Gaussiano, selección BIC, matriz de transición | Modelado formal de estados |

Todos los tests se aplicaron sobre retornos (no sobre precio) para evitar sesgo de no-estacionariedad. Los indicadores técnicos tradicionales fueron excluidos deliberadamente por su sesgo hacia datos con información fundamental.

---

## 3. Resultados por bloque

### Bloque A — Eficiencia / aleatoriedad

**Resultado global:** La mayoría de instrumentos se comportan como random walk puro.

- **ADF sobre precio:** todos p > 0.05 — no estacionario como se espera en cualquier activo.
- **ADF sobre retornos:** todos p ≈ 0.0 — retornos estacionarios. Sanidad confirmada.
- **Hurst exponent:** todos H entre 0.44–0.54 (centrado en 0.50) — sin memoria de largo plazo en ningún instrumento.
- **Variance Ratio (lags 5 y 20):** todos VR entre 0.88–1.22 — consistente con random walk.

**Anomalía crítica detectada — Runs Test:**

SwitchX y TrendX en timeframes bajos presentan z-scores extremos:

| Instrumento | TF | Runs z-score | Esperado |
|---|---|---|---|
| SwitchX 1800 | M5 | **-221.5** | -1.96 a +1.96 |
| SwitchX 600 | M5 | **-181.4** | -1.96 a +1.96 |
| TrendX 1800 | M5 | **-175.4** | -1.96 a +1.96 |
| TrendX 600 | M5 | **-129.3** | -1.96 a +1.96 |
| TrendX 1200 | M15 | **-62.5** | -1.96 a +1.96 |

Un z negativo extremo indica **muchas menos rachas de las esperadas por azar** — los retornos tienden a mantener el mismo signo por períodos anómalos. En términos prácticos: cuando el precio sube en una vela M5, tiene probabilidad anormalmente alta de seguir subiendo en la siguiente. Esta estructura desaparece completamente en H4.

---

### Bloque B — Estructura en volatilidad

**Resultado global:** Casi sin clustering de volatilidad — con 2 excepciones significativas.

De 105 combinaciones, solo 2 pasaron el umbral ARCH-LM formal (p < 0.05):

| Instrumento | TF | ARCH-LM p | Persistencia GARCH | Half-life |
|---|---|---|---|---|
| PainX 800 | H1 | 0.015 | 0.657 | 1.65 barras |
| **TrendX 1800** | **M30** | **0.020** | **0.900** | **6.58 barras** |

TrendX 1800 M30 muestra persistencia GARCH de 0.90 — cuando entra en modo volátil, permanece volátil durante ~3.3 horas. Combinado con la anomalía de Bloque A, TrendX 1800 presenta estructura en dos dimensiones independientes.

**Señales secundarias (Ljung-Box sobre absolutos):**

| Instrumento | TF | LB abs p10 |
|---|---|---|
| PainX 800 | M15 | 0.000020 |
| TrendX 1800 | M30 | 0.000117 |
| TrendX 1200 | M15 | 0.000225 |

**Volatility rolling ratio > 3 (posibles regímenes):**

Casi todos los valores extremos aparecen en M5, con TrendX 1800 M5 alcanzando ratio 4.17 — la volatilidad en el período más activo es 4× la del período más calmo.

---

### Bloque C — Regímenes y cambios estructurales

**Resultado global inesperado:** El 100% de los 105 instrumentos muestra evidencia de regímenes.

Todos presentan:
- `cusum_signal = SI` — shifts en la media detectados en todos
- `vol_regime_persistent = SI` — regímenes de volatilidad persistentes
- `vol_regime_acf` entre 0.86 y 0.94 — altísima autocorrelación del estado de volatilidad

**Densidad de changepoints uniforme:**

El algoritmo PELT detectó aproximadamente 1 changepoint cada 55-60 barras en todos los instrumentos y timeframes. Esta uniformidad sugiere que el mecanismo de cambio de volatilidad está hardcodeado en el generador a una frecuencia fija, independiente del instrumento.

**Análisis FFT — ciclos de volatilidad:**

TrendX 1800 M5 muestra períodos FFT dominantes en 12, 4 y 3 barras — ciclos cortos reales. En contraste, otros instrumentos muestran períodos FFT = longitud total de la serie, indicando drift de largo plazo en la volatilidad pero sin ciclos repetitivos.

---

### Fase 0b — Modelado HMM de regímenes

Se aplicó HMM Gaussiano con selección automática de estados (criterio BIC, 2–4 estados) sobre 11 instrumentos prioritarios usando 4 features de volatilidad: volatilidad rodante, retorno absoluto, rango high-low normalizado y aceleración de volatilidad.

**Número óptimo de estados:**

La mayoría requiere **4 estados latentes** — el generador es más complejo que un simple binario volátil/calmo.

**TrendX 1800 M5 — distribución de estados:**

| Estado | Vol media | % tiempo | Duración media |
|---|---|---|---|
| VOL_1 (base) | 0.000070 | **69.2%** | 3.57 barras |
| VOL_0 | 0.000064 | 15.2% | 1.46 barras |
| VOL_2 | 0.000074 | 9.1% | 1.08 barras |
| VOL_3 (spike) | 0.000095 | 6.5% | 1.16 barras |

El instrumento pasa 69% del tiempo en estado base (VOL_1). Los episodios de alta volatilidad (VOL_3) duran ~1.16 barras en promedio y representan el 6.5% del tiempo.

**Matriz de transición TrendX 1800 M5:**

Desde cualquier estado, la mayor probabilidad de transición es hacia VOL_1 (52–74%). VOL_1 actúa como atractor — el sistema siempre tiende a volver al estado base. Los regímenes especiales son transitorios.

**PainX 800 H1 — estructura diferente:**

Presenta transiciones prohibidas entre algunos estados (probabilidad = 0.000), sugiriendo un generador con secuencia fija de estados en lugar de un generador libre.

---

## 4. Conclusión — ¿Existe ventaja estadística?

**Sí, en instrumentos y dimensiones específicas:**

| Tipo de ventaja | Instrumento | TF | Evidencia |
|---|---|---|---|
| **Persistencia direccional** | TrendX 1800, SwitchX 1800 | M5 | Runs z = -175 a -221 |
| **Persistencia direccional** | TrendX 600, SwitchX 600 | M5/M15 | Runs z = -62 a -129 |
| **Clustering de volatilidad** | TrendX 1800 | M30 | GARCH persistence = 0.90 |
| **Regímenes detectables** | TrendX 1800, SwitchX 1800 | M5/M15 | HMM 4 estados, acf > 0.93 |
| **Secuencia fija de estados** | PainX 800 | H1 | Transiciones prohibidas |

**Lo que NO existe (confirmado):**
- Ventaja direccional de largo plazo (Hurst ≈ 0.50 en todos)
- Mean-reversion estadísticamente significativa (VR ≈ 1.0 en todos)
- Clustering de volatilidad generalizado (solo 2 de 105 pasan ARCH-LM)

**Naturaleza de la ventaja encontrada:**

La ventaja no es direccional de largo plazo sino de **persistencia de corto plazo en TF bajos**. El generador de TrendX y SwitchX produce rachas de dirección detectables estadísticamente en M5/M15 que se promedian y desaparecen en H4. Adicionalmente, la estructura de 4 regímenes en volatilidad es predecible y persistente, lo que permite anticipar el comportamiento del instrumento a corto plazo.

---

## 5. Instrumentos prioritarios para Fase 1

| Prioridad | Instrumento | TF objetivo | Tipo de estrategia sugerida |
|---|---|---|---|
| 1 | **TrendX 1800** | M5 / M30 | Seguimiento de rachas + timing por régimen HMM |
| 2 | **SwitchX 1800** | M5 | Seguimiento de rachas |
| 3 | **TrendX 1200** | M5 / M15 | Seguimiento de rachas |
| 4 | **PainX 800** | H1 | Explotación de secuencia fija de estados |

---

## 6. Limitaciones y consideraciones

- Los resultados son estadísticos, no deterministas — la ventaja es probabilística.
- El historial disponible (~100,000 barras M5 ≈ 347 días) es suficiente para detección estadística pero limitado para validación walk-forward robusta.
- El generador podría ser actualizado por el broker en cualquier momento, invalidando los patrones detectados — monitoreo continuo recomendado.
- La ventaja de persistencia direccional en M5 es estadísticamente significativa pero la magnitud del efecto (z-score no implica tamaño del efecto) requiere validación en backtesting con costos reales de spread.

---

## 7. Próximos pasos — Fase 1

1. Diseño de estrategia basada en regímenes HMM de TrendX 1800
2. Backtesting walk-forward con spread real incluido
3. Validación de persistencia direccional M5: ¿es suficiente para superar el spread?
4. Optimización de parámetros de entrada/salida condicionados al estado HMM actual
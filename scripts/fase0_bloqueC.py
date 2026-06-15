import os, re
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

# ── dependencias opcionales ──────────────────────────────────────────────────
try:
    import ruptures as rpt
    HAS_RUPTURES = True
except ImportError:
    HAS_RUPTURES = False
    print("AVISO: 'ruptures' no instalado. Changepoint detection deshabilitado.")
    print("       Instala con: pip install ruptures")

try:
    from hmmlearn import hmm
    HAS_HMM = False  # se activa en Fase 0b, aquí solo preparamos
except ImportError:
    HAS_HMM = False

# ── parser y carga ───────────────────────────────────────────────────────────
def parse_filename(filename):
    name = filename.replace('.csv', '')
    m = re.match(r'^(.+?)\s+(\d+)([A-Z]\d*[A-Z]?[\d]*)$', name)
    if m:
        symbol = m.group(1) + ' ' + m.group(2)
        timeframe = m.group(3)
    else:
        symbol = name
        timeframe = 'UNKNOWN'
    return symbol, timeframe

def load_csv(filepath):
    df = pd.read_csv(filepath, encoding='utf-16-le', header=None,
                     names=['datetime','open','high','low','close','vol','spread'])
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y.%m.%d %H:%M')
    return df.set_index('datetime')[['open','high','low','close']]

# ── CUSUM sobre media de retornos ────────────────────────────────────────────
def cusum_test(series, threshold_multiplier=5.0):
    """
    CUSUM sobre retornos: detecta shifts en la media.
    Retorna: n_breaks (número de cruces del umbral), max_cusum (magnitud máxima)
    Un CUSUM alto indica que la media cambió estructuralmente en algún punto.
    """
    mu = series.mean()
    sigma = series.std()
    threshold = threshold_multiplier * sigma
    cusum_pos = np.zeros(len(series))
    cusum_neg = np.zeros(len(series))
    for i in range(1, len(series)):
        cusum_pos[i] = max(0, cusum_pos[i-1] + series.iloc[i] - mu)
        cusum_neg[i] = min(0, cusum_neg[i-1] + series.iloc[i] - mu)
    breaks_pos = (cusum_pos > threshold).sum()
    breaks_neg = (cusum_neg < -threshold).sum()
    max_cusum = max(cusum_pos.max(), abs(cusum_neg.min()))
    return int(breaks_pos + breaks_neg), float(max_cusum), float(threshold)

# ── Rolling ADF (estacionariedad por ventanas) ───────────────────────────────
def rolling_adf(price_series, window=500, step=100):
    """
    ADF en ventanas deslizantes sobre el precio.
    Detecta si las propiedades estadísticas son estables o cambian.
    Retorna: % de ventanas donde precio es NO estacionario (esperado > 90%)
             Si baja mucho → hay sub-períodos con mean-reversion
    """
    results = []
    indices = range(0, len(price_series) - window, step)
    for i in indices:
        segment = price_series.iloc[i:i+window]
        try:
            pval = adfuller(segment)[1]
            results.append(pval)
        except:
            results.append(np.nan)
    results = np.array(results)
    results = results[~np.isnan(results)]
    if len(results) == 0:
        return np.nan, np.nan, np.nan
    pct_nonstationary = (results > 0.05).mean()
    mean_pval = results.mean()
    min_pval = results.min()
    return float(pct_nonstationary), float(mean_pval), float(min_pval)

# ── Changepoint detection (ruptures) ─────────────────────────────────────────
def detect_changepoints(series, n_bkps=5, model="rbf"):
    """
    Detecta cambios estructurales en la varianza de la serie.
    Usamos la varianza (no el precio) para detectar regímenes de volatilidad.
    model="rbf" es robusto para series financieras.
    Retorna: índices de los breakpoints, costo total del modelo
    """
    if not HAS_RUPTURES:
        return [], np.nan
    try:
        signal = series.values.reshape(-1, 1)
        algo = rpt.Pelt(model=model, min_size=50, jump=5).fit(signal)
        breakpoints = algo.predict(pen=np.log(len(signal)) * signal.var())
        # excluir el último punto (siempre incluido por ruptures)
        breakpoints = [b for b in breakpoints if b < len(signal)]
        return breakpoints, len(breakpoints)
    except:
        return [], np.nan

# ── Análisis espectral (FFT sobre volatilidad) ───────────────────────────────
def spectral_analysis(returns, top_n=3):
    """
    FFT sobre volatilidad (retornos absolutos).
    Detecta si hay ciclos periódicos en cuándo el mercado es volátil.
    Retorna: frecuencias dominantes (en barras) y su potencia relativa.
    Si hay ciclos claros → el generador tiene periodicidad interna.
    """
    vol = np.abs(returns.values)
    vol_detrended = vol - vol.mean()
    fft_vals = np.fft.rfft(vol_detrended)
    power = np.abs(fft_vals) ** 2
    freqs = np.fft.rfftfreq(len(vol_detrended))
    # excluir frecuencia 0 (DC component)
    power[0] = 0
    top_idx = np.argsort(power)[-top_n:][::-1]
    top_periods = [round(1.0 / freqs[i]) if freqs[i] > 0 else np.nan for i in top_idx]
    top_powers  = [float(power[i]) for i in top_idx]
    total_power = power.sum()
    top_power_pct = [p / total_power * 100 for p in top_powers]
    return top_periods, top_power_pct

# ── Régimen de volatilidad simple (umbral) ───────────────────────────────────
def volatility_regime_stats(returns, window=50, high_pct=75):
    """
    Clasifica cada barra en régimen alto/bajo de volatilidad.
    Umbral = percentil 75 de volatilidad rodante.
    Retorna: % tiempo en régimen alto, duración media de cada régimen,
             y si los regímenes son persistentes (autocorrelación del estado)
    """
    roll_vol = returns.rolling(window).std().dropna()
    threshold = roll_vol.quantile(high_pct / 100)
    regime = (roll_vol > threshold).astype(int)
    # duración media de rachas
    changes = np.diff(regime.values)
    starts = np.where(changes != 0)[0] + 1
    if len(starts) < 2:
        return float(regime.mean()), np.nan, np.nan
    durations = np.diff(np.concatenate([[0], starts, [len(regime)]]))
    mean_duration = float(durations.mean())
    pct_high = float(regime.mean())
    # autocorrelación del estado (persistencia del régimen)
    regime_acf = float(pd.Series(regime.values).autocorr(lag=1))
    return pct_high, mean_duration, regime_acf

# ── análisis por archivo ──────────────────────────────────────────────────────
def analyze_symbol(filepath):
    df = load_csv(filepath)
    returns = df['close'].pct_change().dropna()
    price   = df['close']

    res = {}
    res['n_obs'] = len(df)

    # CUSUM sobre retornos
    cusum_breaks, cusum_max, cusum_thresh = cusum_test(returns)
    res['cusum_breaks']      = cusum_breaks
    res['cusum_max']         = cusum_max
    res['cusum_signal']      = 'SI' if cusum_breaks > 10 else 'NO'

    # Rolling ADF sobre precio
    pct_ns, mean_pval, min_pval = rolling_adf(price)
    res['radf_pct_nonstationary'] = pct_ns
    res['radf_mean_pval']         = mean_pval
    res['radf_min_pval']          = min_pval
    res['radf_anomaly']           = 'SI' if (pct_ns is not np.nan and pct_ns < 0.85) else 'NO'

    # Changepoints en volatilidad
    bkps, n_bkps = detect_changepoints(np.abs(returns))
    res['n_changepoints']    = n_bkps if not np.isnan(n_bkps) else 0
    res['changepoints_idx']  = str(bkps[:10]) if bkps else '[]'

    # Análisis espectral
    periods, powers = spectral_analysis(returns)
    for i, (p, pw) in enumerate(zip(periods, powers), 1):
        res[f'fft_period_{i}_bars'] = p
        res[f'fft_power_{i}_pct']   = round(pw, 4)

    # Regímenes de volatilidad
    pct_high, mean_dur, regime_acf = volatility_regime_stats(returns)
    res['vol_regime_pct_high']  = pct_high
    res['vol_regime_mean_dur']  = mean_dur
    res['vol_regime_acf']       = regime_acf
    res['vol_regime_persistent'] = 'SI' if (regime_acf is not np.nan and regime_acf > 0.3) else 'NO'

    return res

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Prioridad: TrendX primero (mayor evidencia en bloques A y B)
    PRIORITY = ['TrendX', 'SwitchX', 'PainX']

    data_dir   = "./data"
    result_dir = "./results"
    os.makedirs(result_dir, exist_ok=True)

    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]

    # ordenar por prioridad
    def priority_key(f):
        for i, p in enumerate(PRIORITY):
            if p.lower() in f.lower():
                return i
        return len(PRIORITY)
    files = sorted(files, key=priority_key)

    print(f"Archivos encontrados: {len(files)}")
    print(f"Ruptures disponible: {HAS_RUPTURES}\n")

    rows = []
    for i, f in enumerate(files, 1):
        print(f"[{i:03d}/{len(files)}] {f} ...", end=' ', flush=True)
        try:
            symbol, tf = parse_filename(f)
            res = analyze_symbol(os.path.join(data_dir, f))
            res['symbol']    = symbol
            res['timeframe'] = tf
            rows.append(res)
            cusum  = res['cusum_signal']
            radf   = res['radf_anomaly']
            regime = res['vol_regime_persistent']
            n_bkps = res['n_changepoints']
            print(f"OK | cusum={cusum} | radf_anomaly={radf} | regime_persistent={regime} | changepoints={n_bkps}")
        except Exception as e:
            print(f"ERROR: {e}")

    out = pd.DataFrame(rows)

    # reordenar columnas
    base_cols = ['symbol','timeframe','n_obs',
                 'cusum_breaks','cusum_max','cusum_signal',
                 'radf_pct_nonstationary','radf_mean_pval','radf_min_pval','radf_anomaly',
                 'n_changepoints','changepoints_idx',
                 'fft_period_1_bars','fft_power_1_pct',
                 'fft_period_2_bars','fft_power_2_pct',
                 'fft_period_3_bars','fft_power_3_pct',
                 'vol_regime_pct_high','vol_regime_mean_dur',
                 'vol_regime_acf','vol_regime_persistent']
    out = out[[c for c in base_cols if c in out.columns]]

    out_path = os.path.join(result_dir, 'fase0_bloqueC.csv')
    out.to_csv(out_path, index=False)

    print(f"\n{'='*60}")
    print(f"Resultados guardados en {out_path}")

    print(f"\n── Instrumentos con CUSUM signal ──")
    print(out[out['cusum_signal']=='SI'][['symbol','timeframe','cusum_breaks','cusum_max']].to_string(index=False))

    print(f"\n── Instrumentos con régimen persistente ──")
    print(out[out['vol_regime_persistent']=='SI'][['symbol','timeframe','vol_regime_acf','vol_regime_mean_dur']].to_string(index=False))

    print(f"\n── Instrumentos con anomalía rolling ADF ──")
    print(out[out['radf_anomaly']=='SI'][['symbol','timeframe','radf_pct_nonstationary','radf_min_pval']].to_string(index=False))
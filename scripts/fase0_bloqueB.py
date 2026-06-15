import os, re
import pandas as pd
import numpy as np
from statsmodels.stats.diagnostic import het_arch
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import acf
from arch import arch_model
import warnings
warnings.filterwarnings('ignore')

# ── parser ──────────────────────────────────────────────────────────────────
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

# ── tests ────────────────────────────────────────────────────────────────────
def arch_lm_test(returns, lags=10):
    """ARCH-LM: detecta heterocedasticidad condicional (clustering de volatilidad)"""
    try:
        lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(returns, nlags=lags)
        return lm_pvalue
    except:
        return np.nan

def ljungbox_abs(returns, lags=[10, 20]):
    """Ljung-Box sobre retornos absolutos (complemento al de retornos cuadrados)"""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    try:
        lb = acorr_ljungbox(np.abs(returns), lags=lags, return_df=True)
        return lb['lb_pvalue'].iloc[0], lb['lb_pvalue'].iloc[1]
    except:
        return np.nan, np.nan

def fit_garch(returns):
    """
    Ajusta GARCH(1,1) si hay evidencia de clustering.
    Retorna: omega, alpha, beta, persistencia (alpha+beta), log-likelihood
    persistencia cercana a 1 = shocks de volatilidad duran mucho
    """
    try:
        model = arch_model(returns * 100, vol='Garch', p=1, q=1, dist='normal')
        res = model.fit(disp='off', show_warning=False)
        params = res.params
        alpha = params.get('alpha[1]', np.nan)
        beta  = params.get('beta[1]', np.nan)
        omega = params.get('omega', np.nan)
        persistence = alpha + beta
        halflife = np.log(0.5) / np.log(persistence) if 0 < persistence < 1 else np.nan
        return omega, alpha, beta, persistence, halflife, res.loglikelihood
    except:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

def volatility_clustering_strength(returns, window=50):
    """
    Autocorrelación media de volatilidad en lags 1-20.
    > 0.1 = clustering presente, > 0.2 = clustering fuerte
    """
    try:
        vol = np.abs(returns)
        acf_vals = acf(vol, nlags=20, fft=True)[1:]  # excluir lag 0
        return np.mean(np.abs(acf_vals))
    except:
        return np.nan

def rolling_volatility_stats(returns, window=100):
    """
    Estadísticas de volatilidad rodante:
    - CV (coef. variación) alto → volatilidad muy variable → posibles regímenes
    - Ratio max/min → qué tan extrema es la diferencia entre periodos
    """
    try:
        roll_std = returns.rolling(window).std().dropna()
        cv = roll_std.std() / roll_std.mean()
        ratio = roll_std.max() / roll_std.min()
        return cv, ratio
    except:
        return np.nan, np.nan

# ── análisis por archivo ──────────────────────────────────────────────────────
def analyze_symbol(filepath):
    df = load_csv(filepath)
    returns = df['close'].pct_change().dropna()

    res = {}
    res['n_obs'] = len(df)

    # ARCH-LM test
    res['arch_lm_pvalue'] = arch_lm_test(returns.values)
    res['arch_clustering'] = 'SI' if (not np.isnan(res['arch_lm_pvalue']) and res['arch_lm_pvalue'] < 0.05) else 'NO'

    # Ljung-Box sobre absolutos
    lb_abs_10, lb_abs_20 = ljungbox_abs(returns.values)
    res['lb_abs_pvalue_10'] = lb_abs_10
    res['lb_abs_pvalue_20'] = lb_abs_20

    # Fuerza de clustering
    res['vol_acf_mean'] = volatility_clustering_strength(returns.values)

    # Volatilidad rodante
    cv, ratio = rolling_volatility_stats(returns)
    res['vol_rolling_cv'] = cv
    res['vol_rolling_ratio'] = ratio

    # GARCH solo si hay evidencia de clustering
    if res['arch_clustering'] == 'SI':
        omega, alpha, beta, persistence, halflife, loglik = fit_garch(returns.values)
        res['garch_alpha'] = alpha
        res['garch_beta'] = beta
        res['garch_persistence'] = persistence
        res['garch_halflife_bars'] = halflife
        res['garch_loglik'] = loglik
    else:
        res['garch_alpha'] = np.nan
        res['garch_beta'] = np.nan
        res['garch_persistence'] = np.nan
        res['garch_halflife_bars'] = np.nan
        res['garch_loglik'] = np.nan

    return res

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    data_dir   = "./data"
    result_dir = "./results"
    os.makedirs(result_dir, exist_ok=True)

    files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    print(f"Archivos encontrados: {len(files)}\n")

    rows = []
    for i, f in enumerate(sorted(files), 1):
        print(f"[{i:03d}/{len(files)}] {f} ...", end=' ', flush=True)
        try:
            symbol, tf = parse_filename(f)
            res = analyze_symbol(os.path.join(data_dir, f))
            res['symbol']    = symbol
            res['timeframe'] = tf
            res['filename']  = f
            rows.append(res)
            clustering = res['arch_clustering']
            persistence = f"{res['garch_persistence']:.3f}" if not np.isnan(res.get('garch_persistence', np.nan)) else 'N/A'
            print(f"OK | clustering={clustering} | GARCH persistence={persistence}")
        except Exception as e:
            print(f"ERROR: {e}")

    out = pd.DataFrame(rows)

    # reordenar columnas
    cols = ['symbol','timeframe','n_obs',
            'arch_lm_pvalue','arch_clustering',
            'lb_abs_pvalue_10','lb_abs_pvalue_20',
            'vol_acf_mean','vol_rolling_cv','vol_rolling_ratio',
            'garch_alpha','garch_beta','garch_persistence','garch_halflife_bars','garch_loglik',
            'filename']
    out = out[[c for c in cols if c in out.columns]]

    out_path = os.path.join(result_dir, 'fase0_bloqueB.csv')
    out.to_csv(out_path, index=False)

    print(f"\n{'='*60}")
    print(f"Resultados guardados en {out_path}")
    print(f"\nResumen de clustering por familia:")
    out['familia'] = out['symbol'].str.extract(r'^([A-Za-z\s]+)')[0].str.strip()
    resumen = out.groupby(['familia','timeframe'])['arch_clustering'].value_counts().unstack(fill_value=0)
    print(resumen.to_string())
    print(f"\nInstrumentos CON clustering detectado:")
    print(out[out['arch_clustering']=='SI'][['symbol','timeframe','arch_lm_pvalue','garch_persistence','garch_halflife_bars']].to_string(index=False))
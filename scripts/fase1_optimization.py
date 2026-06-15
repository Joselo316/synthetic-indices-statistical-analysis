"""
Fase 1 — Optimización de parámetros backtest HMM
Grilla: SL_multiplier × TP_multiplier × entry_states × max_bars
Objetivo: encontrar combinación con Sharpe > 1.0 y PF > 1.5
"""

import os, re, itertools
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── constantes del broker ─────────────────────────────────────────────────────
SPREAD_POINTS     = 44
SPREAD_PRICE      = SPREAD_POINTS * 0.01
STOP_LEVEL_PRICE  = 132 * 0.01   # 1.32
SWAP_PER_BAR_H1   = -2.0 / 24
HMM_WINDOW        = 20

# ── grilla de parámetros ──────────────────────────────────────────────────────
PARAM_GRID = {
    'sl_mult':        [0.5, 1.0, 1.5, 2.0],
    'tp_mult':        [1.0, 1.5, 2.0, 3.0],
    'entry_states':   [[3], [2, 3]],          # solo HIGH vs HIGH+MED-HIGH
    'max_bars':       [3, 5, 10],
    'use_state_exit': [False],                 # desactivar STATE_EXIT
    'min_run':        [1, 2, 3],
}

# ── carga ────────────────────────────────────────────────────────────────────
def load_csv(filepath):
    df = pd.read_csv(filepath, encoding='utf-16-le', header=None,
                     names=['datetime','open','high','low','close','vol','spread'])
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y.%m.%d %H:%M')
    return df.set_index('datetime')[['open','high','low','close']]

# ── HMM (una sola vez por archivo) ───────────────────────────────────────────
def fit_hmm(df, n_states=4, train_pct=0.6):
    returns = df['close'].pct_change()
    features = pd.DataFrame(index=df.index)
    features['vol_roll']  = returns.rolling(HMM_WINDOW).std()
    features['vol_abs']   = returns.abs()
    features['vol_range'] = (df['high'] - df['low']) / df['close']
    features['vol_accel'] = features['vol_roll'].diff()
    features = features.dropna()

    scaler = StandardScaler()
    X      = scaler.fit_transform(features)
    n_train = int(len(X) * train_pct)

    model = hmm.GaussianHMM(
        n_components=n_states, covariance_type='full',
        n_iter=500, random_state=42, tol=1e-6
    )
    model.fit(X[:n_train])
    states_raw = model.predict(X)

    state_vols = {}
    for s in range(n_states):
        mask = states_raw == s
        if mask.sum() > 0:
            state_vols[s] = features['vol_roll'].values[mask].mean()
    order = sorted(state_vols, key=state_vols.get)
    remap = {old: new for new, old in enumerate(order)}
    states = np.array([remap[s] for s in states_raw])

    state_series = pd.Series(states, index=features.index)
    atr = (df['high'] - df['low']).reindex(features.index).rolling(14).mean()
    return state_series, atr, n_train

# ── backtest con parámetros variables ────────────────────────────────────────
def run_backtest(df, state_series, atr, train_idx, params):
    sl_mult        = params['sl_mult']
    tp_mult        = params['tp_mult']
    entry_states   = params['entry_states']
    max_bars       = params['max_bars']
    use_state_exit = params['use_state_exit']
    min_run        = params['min_run']

    price  = df['close'].reindex(state_series.index)
    high_s = df['high'].reindex(state_series.index)
    low_s  = df['low'].reindex(state_series.index)

    returns = price.diff()
    signs   = np.sign(returns)

    # calcular longitud de racha
    run_len = np.zeros(len(signs))
    cur_sign, cur_len = 0, 0
    for i in range(len(signs)):
        s = signs.iloc[i]
        if s == cur_sign and s != 0:
            cur_len += 1
        else:
            cur_sign = s
            cur_len  = 1
        run_len[i] = cur_len if s != 0 else 0

    pnl_list    = []
    in_trade    = False
    entry_price = 0
    direction   = 0
    sl_price    = 0
    tp_price    = 0
    bars_held   = 0
    entry_idx   = 0

    for i in range(train_idx, len(price) - 1):
        bar_close = price.iloc[i]
        bar_high  = high_s.iloc[i]
        bar_low   = low_s.iloc[i]
        bar_atr   = atr.iloc[i] if not np.isnan(atr.iloc[i]) else STOP_LEVEL_PRICE
        bar_state = state_series.iloc[i]
        bar_sign  = int(signs.iloc[i]) if signs.iloc[i] != 0 else 0
        bar_run   = run_len[i]

        if in_trade:
            bars_held += 1
            hit_sl = (direction == 1  and bar_low  <= sl_price) or \
                     (direction == -1 and bar_high >= sl_price)
            hit_tp = (direction == 1  and bar_high >= tp_price) or \
                     (direction == -1 and bar_low  <= tp_price)
            timeout     = bars_held >= max_bars
            state_exit  = use_state_exit and bar_state not in entry_states

            if hit_tp:
                exit_p = tp_price
            elif hit_sl:
                exit_p = sl_price
            elif timeout or state_exit:
                exit_p = bar_close - direction * SPREAD_PRICE / 2
            else:
                continue

            pnl = direction * (exit_p - entry_price) / 0.01 - SPREAD_POINTS
            pnl_list.append(pnl)
            in_trade = False

        if not in_trade and bar_sign != 0 and \
           bar_state in entry_states and bar_run >= min_run:
            entry_price = bar_close + bar_sign * SPREAD_PRICE / 2
            direction   = bar_sign
            sl_dist     = max(bar_atr * sl_mult, STOP_LEVEL_PRICE)
            tp_dist     = max(bar_atr * tp_mult, STOP_LEVEL_PRICE * 1.5)
            sl_price    = entry_price - direction * sl_dist
            tp_price    = entry_price + direction * tp_dist
            in_trade    = True
            bars_held   = 0
            entry_idx   = i

    return np.array(pnl_list)

# ── métricas rápidas ──────────────────────────────────────────────────────────
def quick_metrics(pnl_arr):
    if len(pnl_arr) < 10:
        return None
    wins      = pnl_arr[pnl_arr > 0]
    losses    = pnl_arr[pnl_arr <= 0]
    gross_win = wins.sum() if len(wins) > 0 else 0
    gross_los = abs(losses.sum()) if len(losses) > 0 else 1e-9
    pf        = gross_win / gross_los
    std       = pnl_arr.std()
    sharpe    = (pnl_arr.mean() / std * np.sqrt(252)) if std > 0 else 0
    equity    = np.cumsum(pnl_arr)
    peak      = np.maximum.accumulate(equity)
    max_dd    = (equity - peak).min()
    return {
        'n_trades':    len(pnl_arr),
        'win_rate':    round(len(wins) / len(pnl_arr) * 100, 1),
        'pf':          round(pf, 3),
        'sharpe':      round(sharpe, 3),
        'total_pnl':   round(equity[-1], 1),
        'max_dd':      round(max_dd, 1),
        'mean_pnl':    round(pnl_arr.mean(), 1),
    }

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    TARGET_FILES = [
        'TrendX 1800H1.csv',
        'TrendX 1800M30.csv',
        'TrendX 1800M15.csv',
        'SwitchX 1800M5.csv',
    ]

    data_dir   = "./data"
    result_dir = "./results"
    os.makedirs(result_dir, exist_ok=True)

    available = os.listdir(data_dir)
    files     = [f for f in TARGET_FILES if f in available]

    all_results = []

    for f in files:
        m = re.match(r'^(.+?)\s+(\d+)([A-Z]\d*[A-Z]?[\d]*)\.csv$', f)
        symbol = m.group(1) + ' ' + m.group(2) if m else f
        tf     = m.group(3) if m else 'UNKNOWN'

        print(f"\n{'='*60}")
        print(f"{symbol} {tf} — ajustando HMM...", end=' ', flush=True)
        df = load_csv(os.path.join(data_dir, f))
        state_series, atr, train_idx = fit_hmm(df, n_states=4, train_pct=0.6)
        n_test = len(state_series) - train_idx
        print(f"OK | test={n_test} barras")

        # generar todas las combinaciones
        keys   = list(PARAM_GRID.keys())
        values = list(PARAM_GRID.values())
        combos = list(itertools.product(*values))
        print(f"Corriendo {len(combos)} combinaciones de parámetros...")

        best_sharpe = -999
        best_params = None
        best_metrics = None

        for j, combo in enumerate(combos):
            params = dict(zip(keys, combo))
            pnl    = run_backtest(df, state_series, atr, train_idx, params)
            m_res  = quick_metrics(pnl)
            if m_res is None:
                continue

            row = {'symbol': symbol, 'timeframe': tf, **params, **m_res}
            all_results.append(row)

            if m_res['sharpe'] > best_sharpe:
                best_sharpe  = m_res['sharpe']
                best_params  = params
                best_metrics = m_res

            if (j + 1) % 50 == 0:
                print(f"  [{j+1}/{len(combos)}] mejor Sharpe hasta ahora: {best_sharpe:.3f}")

        print(f"\n  ── Mejor combinación ──")
        print(f"  Params: {best_params}")
        print(f"  Sharpe={best_sharpe:.3f} | PF={best_metrics['pf']:.3f} | "
              f"WR={best_metrics['win_rate']}% | PnL={best_metrics['total_pnl']:.0f} pts | "
              f"Trades={best_metrics['n_trades']}")

    # guardar todos los resultados
    out = pd.DataFrame(all_results)
    out_path = os.path.join(result_dir, 'fase1_optimization.csv')
    out.to_csv(out_path, index=False)

    # top 10 por Sharpe para cada instrumento
    print(f"\n\n{'='*60}")
    print("TOP 10 combinaciones por Sharpe (todos los instrumentos)")
    top = out[out['pf'] > 1.0].sort_values('sharpe', ascending=False).head(20)
    if len(top) > 0:
        print(top[['symbol','timeframe','sl_mult','tp_mult','entry_states',
                    'max_bars','min_run','n_trades','win_rate',
                    'pf','sharpe','total_pnl','max_dd']].to_string(index=False))
    else:
        print("Ninguna combinación alcanzó PF > 1.0")
        print("\nTop 10 por Sharpe sin filtro:")
        top_all = out.sort_values('sharpe', ascending=False).head(10)
        print(top_all[['symbol','timeframe','sl_mult','tp_mult','entry_states',
                        'max_bars','min_run','n_trades','win_rate',
                        'pf','sharpe','total_pnl','max_dd']].to_string(index=False))

    print(f"\nResultados completos → {out_path}")
    print(f"Total combinaciones evaluadas: {len(out)}")
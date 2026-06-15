"""
Análisis de Robustez — Estrategia ganadora SwitchX 1800 M5
Parámetros óptimos: SL=1.5×ATR, TP=3.0×ATR, estado=HIGH, max_bars=3, min_run=1

Tests de robustez:
1. Estabilidad temporal (equity por mes, rolling Sharpe)
2. Walk-forward multi-ventana (5 splits distintos)
3. Sensibilidad de parámetros (vecindad del óptimo)
4. Degradación por spread (spread stress test)
5. Bootstrap de trades (distribución de Sharpe)
"""

import os, re
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── configuración óptima encontrada ──────────────────────────────────────────
BEST_PARAMS = {
    'sl_mult':      1.0,
    'tp_mult':      3.0,
    'entry_states': [3],
    'max_bars':     3,
    'min_run':      1,
}
SPREAD_POINTS    = 44
SPREAD_PRICE     = SPREAD_POINTS * 0.01
STOP_LEVEL_PRICE = 132 * 0.01
HMM_WINDOW       = 20
TARGET_FILE      = 'SwitchX 1800M5.csv'
SECONDARY_FILE   = 'TrendX 1800H1.csv'

# ── carga ────────────────────────────────────────────────────────────────────
def load_csv(filepath):
    df = pd.read_csv(filepath, encoding='utf-16-le', header=None,
                     names=['datetime','open','high','low','close','vol','spread'])
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y.%m.%d %H:%M')
    return df.set_index('datetime')[['open','high','low','close']]

# ── HMM ──────────────────────────────────────────────────────────────────────
def fit_hmm(df, n_states=4, train_end_idx=None):
    returns = df['close'].pct_change()
    features = pd.DataFrame(index=df.index)
    features['vol_roll']  = returns.rolling(HMM_WINDOW).std()
    features['vol_abs']   = returns.abs()
    features['vol_range'] = (df['high'] - df['low']) / df['close']
    features['vol_accel'] = features['vol_roll'].diff()
    features = features.dropna()

    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    if train_end_idx is None:
        train_end_idx = int(len(X) * 0.6)

    model = hmm.GaussianHMM(
        n_components=n_states, covariance_type='full',
        n_iter=500, random_state=42, tol=1e-6
    )
    model.fit(X[:train_end_idx])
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
    return state_series, atr, train_end_idx

# ── backtest core ─────────────────────────────────────────────────────────────
def run_backtest_core(df, state_series, atr, test_start, params, spread_pts=None):
    if spread_pts is None:
        spread_pts = SPREAD_POINTS
    spread_price = spread_pts * 0.01

    sl_mult      = params['sl_mult']
    tp_mult      = params['tp_mult']
    entry_states = params['entry_states']
    max_bars     = params['max_bars']
    min_run      = params['min_run']

    price  = df['close'].reindex(state_series.index)
    high_s = df['high'].reindex(state_series.index)
    low_s  = df['low'].reindex(state_series.index)
    returns = price.diff()
    signs   = np.sign(returns)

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

    trades = []
    in_trade = False
    entry_price = direction = sl_price = tp_price = 0
    bars_held = entry_idx = 0

    for i in range(test_start, len(price) - 1):
        bar_close = price.iloc[i]
        bar_high  = high_s.iloc[i]
        bar_low   = low_s.iloc[i]
        bar_atr   = atr.iloc[i] if not np.isnan(atr.iloc[i]) else STOP_LEVEL_PRICE
        bar_state = state_series.iloc[i]
        bar_sign  = int(signs.iloc[i]) if signs.iloc[i] != 0 else 0
        bar_run   = run_len[i]
        bar_time  = price.index[i]

        if in_trade:
            bars_held += 1
            hit_sl = (direction == 1 and bar_low  <= sl_price) or \
                     (direction == -1 and bar_high >= sl_price)
            hit_tp = (direction == 1 and bar_high >= tp_price) or \
                     (direction == -1 and bar_low  <= tp_price)
            timeout = bars_held >= max_bars

            if hit_tp:
                exit_p = tp_price
            elif hit_sl:
                exit_p = sl_price
            elif timeout:
                exit_p = bar_close - direction * spread_price / 2
            else:
                continue

            pnl = direction * (exit_p - entry_price) / 0.01 - spread_pts
            trades.append({
                'time':       bar_time,
                'pnl_pts':    pnl,
                'exit':       'TP' if hit_tp else ('SL' if hit_sl else 'TO'),
                'bars_held':  bars_held,
                'direction':  direction,
            })
            in_trade = False

        if not in_trade and bar_sign != 0 and \
           bar_state in entry_states and bar_run >= min_run:
            entry_price = bar_close + bar_sign * spread_price / 2
            direction   = bar_sign
            sl_dist     = max(bar_atr * sl_mult, STOP_LEVEL_PRICE)
            tp_dist     = max(bar_atr * tp_mult, STOP_LEVEL_PRICE * 1.5)
            sl_price    = entry_price - direction * sl_dist
            tp_price    = entry_price + direction * tp_dist
            in_trade    = True
            bars_held   = 0
            entry_idx   = i

    return pd.DataFrame(trades)

def sharpe(pnl_arr):
    if len(pnl_arr) < 5:
        return np.nan
    std = pnl_arr.std()
    return (pnl_arr.mean() / std * np.sqrt(252)) if std > 0 else np.nan

def profit_factor(pnl_arr):
    wins = pnl_arr[pnl_arr > 0].sum()
    loss = abs(pnl_arr[pnl_arr <= 0].sum())
    return wins / loss if loss > 0 else np.inf

# ════════════════════════════════════════════════════════════════════════════
# TEST 1 — Estabilidad temporal: equity por mes + rolling Sharpe
# ════════════════════════════════════════════════════════════════════════════
def test_temporal_stability(df, state_series, atr, train_idx):
    print("\n── TEST 1: Estabilidad temporal ──")
    trades_df = run_backtest_core(df, state_series, atr, train_idx, BEST_PARAMS)
    if len(trades_df) == 0:
        print("Sin trades.")
        return trades_df

    trades_df['month'] = trades_df['time'].dt.to_period('M')
    monthly = trades_df.groupby('month')['pnl_pts'].agg(['sum','count','mean'])
    monthly.columns = ['pnl_total', 'n_trades', 'pnl_mean']
    monthly['win_rate'] = trades_df.groupby('month').apply(
        lambda x: (x['pnl_pts'] > 0).mean() * 100)
    monthly['cumulative'] = monthly['pnl_total'].cumsum()

    print(monthly.to_string())

    profitable_months = (monthly['pnl_total'] > 0).sum()
    total_months      = len(monthly)
    print(f"\nMeses rentables: {profitable_months}/{total_months} ({profitable_months/total_months*100:.1f}%)")

    # rolling Sharpe (ventana 500 trades)
    pnl_arr = trades_df['pnl_pts'].values
    window  = min(500, len(pnl_arr) // 4)
    rolling_sh = [sharpe(pnl_arr[max(0,i-window):i]) for i in range(window, len(pnl_arr))]
    print(f"\nRolling Sharpe ({window} trades):")
    print(f"  Min:    {np.nanmin(rolling_sh):.3f}")
    print(f"  Max:    {np.nanmax(rolling_sh):.3f}")
    print(f"  Media:  {np.nanmean(rolling_sh):.3f}")
    print(f"  % > 1:  {(np.array(rolling_sh) > 1.0).mean()*100:.1f}%")

    return trades_df, monthly

# ════════════════════════════════════════════════════════════════════════════
# TEST 2 — Walk-forward multi-ventana (5 splits)
# ════════════════════════════════════════════════════════════════════════════
def test_walk_forward(df, n_splits=5):
    print("\n── TEST 2: Walk-forward multi-ventana ──")
    n = len(df)
    results = []

    for i in range(n_splits):
        train_end = int(n * (0.4 + i * 0.1))
        test_start_bar = train_end
        test_end_bar   = min(int(n * (0.6 + i * 0.1)), n - 1)

        if test_end_bar <= test_start_bar:
            continue

        df_split = df.iloc[:test_end_bar]
        state_series, atr, _ = fit_hmm(df_split, train_end_idx=train_end)
        trades_df = run_backtest_core(df_split, state_series, atr,
                                       test_start_bar, BEST_PARAMS)

        if len(trades_df) < 10:
            continue

        pnl = trades_df['pnl_pts'].values
        sh  = sharpe(pnl)
        pf  = profit_factor(pnl)
        wr  = (pnl > 0).mean() * 100
        equity = np.cumsum(pnl)
        peak   = np.maximum.accumulate(equity)
        max_dd = (equity - peak).min()

        results.append({
            'split':       i + 1,
            'train_bars':  train_end,
            'test_bars':   test_end_bar - test_start_bar,
            'n_trades':    len(trades_df),
            'win_rate':    round(wr, 1),
            'pf':          round(pf, 3),
            'sharpe':      round(sh, 3),
            'total_pnl':   round(equity[-1], 1),
            'max_dd':      round(max_dd, 1),
        })
        print(f"  Split {i+1}: train={train_end} | test={test_end_bar-test_start_bar} bars "
              f"| trades={len(trades_df)} | Sharpe={sh:.3f} | PF={pf:.3f} | WR={wr:.1f}%")

    res_df = pd.DataFrame(results)
    if len(res_df) > 0:
        print(f"\n  Sharpe promedio: {res_df['sharpe'].mean():.3f} ± {res_df['sharpe'].std():.3f}")
        print(f"  Todos positivos: {'SI' if (res_df['sharpe'] > 0).all() else 'NO'}")
        print(f"  Todos Sharpe>1:  {'SI' if (res_df['sharpe'] > 1.0).all() else 'NO'}")
    return res_df

# ════════════════════════════════════════════════════════════════════════════
# TEST 3 — Sensibilidad de parámetros (vecindad del óptimo)
# ════════════════════════════════════════════════════════════════════════════
def test_parameter_sensitivity(df, state_series, atr, train_idx):
    print("\n── TEST 3: Sensibilidad de parámetros ──")
    variations = [
        {'sl_mult': 1.0, 'tp_mult': 2.5, 'entry_states': [3], 'max_bars': 3, 'min_run': 1},
        {'sl_mult': 1.0, 'tp_mult': 3.0, 'entry_states': [3], 'max_bars': 3, 'min_run': 1},
        {'sl_mult': 1.5, 'tp_mult': 2.5, 'entry_states': [3], 'max_bars': 3, 'min_run': 1},
        {'sl_mult': 1.5, 'tp_mult': 3.0, 'entry_states': [3], 'max_bars': 3, 'min_run': 1},  # ÓPTIMO
        {'sl_mult': 1.5, 'tp_mult': 3.5, 'entry_states': [3], 'max_bars': 3, 'min_run': 1},
        {'sl_mult': 2.0, 'tp_mult': 3.0, 'entry_states': [3], 'max_bars': 3, 'min_run': 1},
        {'sl_mult': 2.0, 'tp_mult': 3.5, 'entry_states': [3], 'max_bars': 3, 'min_run': 1},
        {'sl_mult': 1.5, 'tp_mult': 3.0, 'entry_states': [3], 'max_bars': 5, 'min_run': 1},
        {'sl_mult': 1.5, 'tp_mult': 3.0, 'entry_states': [3], 'max_bars': 3, 'min_run': 2},
        {'sl_mult': 1.5, 'tp_mult': 3.0, 'entry_states': [2,3], 'max_bars': 3, 'min_run': 1},
    ]

    results = []
    for p in variations:
        trades_df = run_backtest_core(df, state_series, atr, train_idx, p)
        if len(trades_df) < 10:
            continue
        pnl = trades_df['pnl_pts'].values
        sh  = sharpe(pnl)
        pf  = profit_factor(pnl)
        label = f"SL={p['sl_mult']} TP={p['tp_mult']} st={p['entry_states']} mb={p['max_bars']} mr={p['min_run']}"
        is_optimal = (p == BEST_PARAMS)
        results.append({'params': label, 'sharpe': round(sh,3), 'pf': round(pf,3),
                        'n_trades': len(trades_df), 'optimal': '← ÓPTIMO' if is_optimal else ''})
        print(f"  {label}: Sharpe={sh:.3f} PF={pf:.3f} trades={len(trades_df)} {results[-1]['optimal']}")

    res_df = pd.DataFrame(results)
    sharpes = res_df['sharpe'].values
    print(f"\n  Sharpe vecindad — min:{sharpes.min():.3f} max:{sharpes.max():.3f} std:{sharpes.std():.3f}")
    print(f"  {'ROBUSTO' if sharpes.std() < 0.5 else 'SENSIBLE'} a cambios de parámetros")
    return res_df

# ════════════════════════════════════════════════════════════════════════════
# TEST 4 — Stress test de spread
# ════════════════════════════════════════════════════════════════════════════
def test_spread_stress(df, state_series, atr, train_idx):
    print("\n── TEST 4: Stress test de spread ──")
    spreads = [44, 66, 88, 110, 132, 176]   # 1x, 1.5x, 2x, 2.5x, 3x, 4x spread actual

    results = []
    for sp in spreads:
        trades_df = run_backtest_core(df, state_series, atr, train_idx, BEST_PARAMS, spread_pts=sp)
        if len(trades_df) < 10:
            continue
        pnl = trades_df['pnl_pts'].values
        sh  = sharpe(pnl)
        pf  = profit_factor(pnl)
        tot = pnl.sum()
        results.append({'spread_pts': sp, 'sharpe': round(sh,3), 'pf': round(pf,3),
                        'total_pnl': round(tot,1), 'n_trades': len(trades_df)})
        viable = '✓' if sh > 1.0 and pf > 1.2 else ('~' if sh > 0 else '✗')
        print(f"  Spread {sp:3d} pts ({sp/44:.1f}x): Sharpe={sh:.3f} PF={pf:.3f} PnL={tot:.0f} {viable}")

    return pd.DataFrame(results)

# ════════════════════════════════════════════════════════════════════════════
# TEST 5 — Bootstrap de Sharpe (distribución estadística)
# ════════════════════════════════════════════════════════════════════════════
def test_bootstrap_sharpe(trades_df, n_bootstrap=1000):
    print("\n── TEST 5: Bootstrap distribución de Sharpe ──")
    pnl = trades_df['pnl_pts'].values
    n   = len(pnl)

    bootstrap_sharpes = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(pnl, size=n, replace=True)
        bootstrap_sharpes.append(sharpe(sample))

    bs = np.array(bootstrap_sharpes)
    p5  = np.percentile(bs, 5)
    p25 = np.percentile(bs, 25)
    p50 = np.percentile(bs, 50)
    p75 = np.percentile(bs, 75)
    p95 = np.percentile(bs, 95)
    pct_positive = (bs > 0).mean() * 100
    pct_above_1  = (bs > 1.0).mean() * 100

    print(f"  Sharpe real:    {sharpe(pnl):.3f}")
    print(f"  Bootstrap p5:   {p5:.3f}")
    print(f"  Bootstrap p25:  {p25:.3f}")
    print(f"  Bootstrap p50:  {p50:.3f}")
    print(f"  Bootstrap p75:  {p75:.3f}")
    print(f"  Bootstrap p95:  {p95:.3f}")
    print(f"  % simulaciones Sharpe > 0:   {pct_positive:.1f}%")
    print(f"  % simulaciones Sharpe > 1.0: {pct_above_1:.1f}%")

    verdict = 'ROBUSTO' if p5 > 0.5 else ('ACEPTABLE' if p5 > 0 else 'FRAGIL')
    print(f"\n  Veredicto bootstrap: {verdict}")
    return {'p5': p5, 'p50': p50, 'p95': p95, 'pct_above_1': pct_above_1, 'verdict': verdict}

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    data_dir   = "./data"
    result_dir = "./results"
    os.makedirs(result_dir, exist_ok=True)

    print(f"{'='*60}")
    print(f"ANÁLISIS DE ROBUSTEZ — SwitchX 1800 M5")
    print(f"Params óptimos: {BEST_PARAMS}")
    print(f"Spread real: {SPREAD_POINTS} pts")
    print(f"{'='*60}")

    # cargar y preparar
    filepath = os.path.join(data_dir, TARGET_FILE)
    df = load_csv(filepath)
    print(f"\nDatos: {len(df)} barras | {df.index[0]} → {df.index[-1]}")

    print("\nAjustando HMM...", end=' ', flush=True)
    state_series, atr, train_idx = fit_hmm(df, n_states=4, train_end_idx=int(len(df)*0.6))
    n_test = len(state_series) - train_idx
    print(f"OK | train={train_idx} | test={n_test} barras")

    # TEST 1 — estabilidad temporal
    result_t1 = test_temporal_stability(df, state_series, atr, train_idx)
    trades_base = result_t1[0] if isinstance(result_t1, tuple) else pd.DataFrame()

    # TEST 2 — walk-forward multi-ventana
    result_t2 = test_walk_forward(df, n_splits=5)

    # TEST 3 — sensibilidad
    result_t3 = test_parameter_sensitivity(df, state_series, atr, train_idx)

    # TEST 4 — stress spread
    result_t4 = test_spread_stress(df, state_series, atr, train_idx)

    # TEST 5 — bootstrap
    if len(trades_base) > 50:
        result_t5 = test_bootstrap_sharpe(trades_base, n_bootstrap=2000)
    else:
        print("\n── TEST 5: Bootstrap — insuficientes trades ──")
        result_t5 = {}

    # guardar resultados
    if isinstance(result_t1, tuple) and len(result_t1) > 1:
        result_t1[1].to_csv(os.path.join(result_dir, 'robustez_monthly.csv'))
    result_t2.to_csv(os.path.join(result_dir, 'robustez_walkforward.csv'), index=False)
    result_t3.to_csv(os.path.join(result_dir, 'robustez_sensitivity.csv'), index=False)
    result_t4.to_csv(os.path.join(result_dir, 'robustez_spread.csv'), index=False)

    # resumen final
    print(f"\n{'='*60}")
    print("RESUMEN DE ROBUSTEZ")
    print(f"{'='*60}")
    wf_sharpes = result_t2['sharpe'].values if len(result_t2) > 0 else []
    sens_sharpes = result_t3['sharpe'].values if len(result_t3) > 0 else []

    checks = {
        'Walk-forward consistente (todos splits Sharpe>1)': all(s > 1.0 for s in wf_sharpes),
        'Walk-forward positivo (todos splits Sharpe>0)':    all(s > 0.0 for s in wf_sharpes),
        'Sensibilidad baja (std Sharpe vecindad < 0.5)':    sens_sharpes.std() < 0.5 if len(sens_sharpes) > 0 else False,
        'Aguanta 1.5x spread (Sharpe>1)':                   result_t4[result_t4['spread_pts']==66]['sharpe'].values[0] > 1.0 if len(result_t4[result_t4['spread_pts']==66]) > 0 else False,
        'Aguanta 2x spread (Sharpe>0)':                     result_t4[result_t4['spread_pts']==88]['sharpe'].values[0] > 0.0 if len(result_t4[result_t4['spread_pts']==88]) > 0 else False,
        'Bootstrap p5 > 0.5':                               result_t5.get('p5', 0) > 0.5,
    }

    for check, passed in checks.items():
        print(f"  {'✓' if passed else '✗'} {check}")

    passed_count = sum(checks.values())
    total_checks = len(checks)
    verdict = 'APTO PARA DEMO' if passed_count >= 4 else \
              ('MARGINAL' if passed_count >= 2 else 'NO APTO')
    print(f"\n  {passed_count}/{total_checks} checks pasados → {verdict}")
    print(f"\nArchivos guardados en {result_dir}/robustez_*.csv")
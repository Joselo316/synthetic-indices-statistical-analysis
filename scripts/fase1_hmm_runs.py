"""
Fase 1 — Análisis de rachas condicionado al estado HMM
Objetivo: determinar si las rachas en estados de alta volatilidad (HMM)
          superan el costo real de round-trip (88 puntos)
"""

import os, re
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── constantes del broker ─────────────────────────────────────────────────────
SPREAD_POINTS     = 44      # spread real medido en MT5
ROUND_TRIP_POINTS = 88      # entrada + salida
POINT             = 0.01    # TrendX 1800 tiene 2 dígitos
ROUND_TRIP_PRICE  = ROUND_TRIP_POINTS * POINT  # 0.88 precio
MIN_RATIO         = 1.5     # ratio mínimo para considerar viable

# ── carga ────────────────────────────────────────────────────────────────────
def load_csv(filepath):
    df = pd.read_csv(filepath, encoding='utf-16-le', header=None,
                     names=['datetime','open','high','low','close','vol','spread'])
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y.%m.%d %H:%M')
    return df.set_index('datetime')[['open','high','low','close']]

# ── HMM (mismo setup que Fase 0b) ───────────────────────────────────────────
def build_features(df, window=20):
    returns = df['close'].pct_change()
    features = pd.DataFrame(index=df.index)
    features['vol_roll']  = returns.rolling(window).std()
    features['vol_abs']   = returns.abs()
    features['vol_range'] = (df['high'] - df['low']) / df['close']
    features['vol_accel'] = features['vol_roll'].diff()
    return features.dropna()

def fit_hmm_states(df, n_states=4):
    features        = build_features(df)
    scaler          = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type='full',
        n_iter=500,
        random_state=42,
        tol=1e-6
    )
    model.fit(features_scaled)
    states = model.predict(features_scaled)

    # ordenar estados por volatilidad media (0=LOW, n-1=HIGH)
    state_vols = {}
    for s in range(n_states):
        mask = states == s
        state_vols[s] = features['vol_roll'][mask].mean()
    order = sorted(state_vols, key=state_vols.get)
    remap = {old: new for new, old in enumerate(order)}
    states_remapped = np.array([remap[s] for s in states])

    state_series = pd.Series(states_remapped, index=features.index, name='hmm_state')
    return state_series, model, state_vols

# ── análisis de rachas condicionado a estado HMM ─────────────────────────────
def analyze_runs_by_state(df, state_series, n_states=4):
    """
    Para cada estado HMM, mide:
    - longitud media de racha
    - movimiento de precio acumulado
    - ratio vs round-trip real
    - % de rachas viables (ratio > MIN_RATIO)
    """
    # alinear precio con estados
    price = df['close'].reindex(state_series.index)
    returns = price.diff()
    signs   = np.sign(returns.dropna())
    price   = price.reindex(signs.index)
    states  = state_series.reindex(signs.index)

    results_by_state = {}

    for state in range(n_states):
        # filtrar solo barras en este estado
        mask   = states == state
        s_signs = signs[mask]
        s_price = price[mask]

        if len(s_signs) < 10:
            continue

        # detectar rachas dentro del estado
        runs = []
        vals       = s_signs.values
        price_vals = s_price.values
        i = 0
        while i < len(vals):
            if vals[i] == 0:
                i += 1
                continue
            j = i + 1
            while j < len(vals) and vals[j] == vals[i]:
                j += 1
            length     = j - i
            price_move = abs(price_vals[min(j, len(price_vals)-1)] - price_vals[i])
            runs.append({'length': length, 'price_move': price_move, 'direction': int(vals[i])})
            i = j

        runs_df   = pd.DataFrame(runs)
        long_runs = runs_df[runs_df['length'] >= 2]

        state_label = ['LOW', 'MED-LOW', 'MED-HIGH', 'HIGH'][state] if n_states == 4 else str(state)

        results_by_state[state] = {
            'state_label':          state_label,
            'n_bars_in_state':      int(mask.sum()),
            'pct_time_in_state':    round(mask.mean() * 100, 2),
            'total_runs':           len(runs_df),
            'mean_run_length':      round(runs_df['length'].mean(), 2),
            'pct_runs_gte_2':       round((runs_df['length'] >= 2).mean() * 100, 2),
            'pct_runs_gte_3':       round((runs_df['length'] >= 3).mean() * 100, 2),
            'pct_runs_gte_5':       round((runs_df['length'] >= 5).mean() * 100, 2),
            'mean_move_all_pts':    round(runs_df['price_move'].mean() / POINT, 2),
            'mean_move_2plus_pts':  round(long_runs['price_move'].mean() / POINT, 2) if len(long_runs) > 0 else 0,
            'p50_move_pts':         round(runs_df['price_move'].quantile(0.50) / POINT, 2),
            'p75_move_pts':         round(runs_df['price_move'].quantile(0.75) / POINT, 2),
            'p90_move_pts':         round(runs_df['price_move'].quantile(0.90) / POINT, 2),
            'ratio_vs_roundtrip':   round((long_runs['price_move'].mean() / POINT) / ROUND_TRIP_POINTS, 2) if len(long_runs) > 0 else 0,
            'pct_runs_viable':      round((long_runs['price_move'] / POINT > ROUND_TRIP_POINTS * MIN_RATIO).mean() * 100, 2) if len(long_runs) > 0 else 0,
            'viable':               'SI' if (len(long_runs) > 0 and (long_runs['price_move'].mean() / POINT) > ROUND_TRIP_POINTS * MIN_RATIO) else 'NO',
        }

    return results_by_state

# ── análisis de transiciones hacia estado HIGH ────────────────────────────────
def analyze_high_state_entry(state_series):
    """
    ¿Cuántas barras antes de entrar en estado HIGH podemos detectarlo?
    Mide la secuencia típica de estados antes de HIGH.
    """
    states = state_series.values
    high_state = state_series.max()  # el estado más alto = HIGH

    pre_high = []
    for i in range(2, len(states)):
        if states[i] == high_state and states[i-1] != high_state:
            # entrada a HIGH — ¿qué estado venía antes?
            pre_high.append({
                'prev_1': states[i-1],
                'prev_2': states[i-2] if i >= 2 else -1,
            })

    if not pre_high:
        return {}

    pre_df = pd.DataFrame(pre_high)
    return {
        'n_high_entries':      len(pre_df),
        'prev_state_dist':     pre_df['prev_1'].value_counts().to_dict(),
        'pct_from_med_high':   round((pre_df['prev_1'] == high_state - 1).mean() * 100, 2),
    }

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    TARGET_FILES = [
        'TrendX 1800M5.csv',
        'TrendX 1800M15.csv',
        'TrendX 1800M30.csv',
        'TrendX 1800H1.csv',
        'SwitchX 1800M5.csv',
        'SwitchX 1800M15.csv',
    ]

    data_dir   = "./data"
    result_dir = "./results"
    os.makedirs(result_dir, exist_ok=True)

    available = os.listdir(data_dir)
    files     = [f for f in TARGET_FILES if f in available]

    print(f"Round-trip real: {ROUND_TRIP_POINTS} puntos ({ROUND_TRIP_PRICE} precio)")
    print(f"Ratio mínimo viable: {MIN_RATIO}x → necesita >{ROUND_TRIP_POINTS * MIN_RATIO:.0f} pts por racha\n")

    all_rows = []

    for i, f in enumerate(files, 1):
        print(f"\n{'='*60}")
        m = re.match(r'^(.+?)\s+(\d+)([A-Z]\d*[A-Z]?[\d]*)\.csv$', f)
        symbol = m.group(1) + ' ' + m.group(2) if m else f
        tf     = m.group(3) if m else 'UNKNOWN'
        print(f"[{i}/{len(files)}] {symbol} {tf}")

        df = load_csv(os.path.join(data_dir, f))

        print("  Ajustando HMM...", end=' ', flush=True)
        state_series, model, state_vols = fit_hmm_states(df, n_states=4)
        print("OK")

        print("  Analizando rachas por estado...")
        results = analyze_runs_by_state(df, state_series, n_states=4)
        entry   = analyze_high_state_entry(state_series)

        print(f"\n  {'Estado':<10} {'%Tiempo':>7} {'Dur.media':>9} {'Mov.medio(pts)':>14} {'Ratio':>7} {'Viable':>7}")
        print(f"  {'-'*60}")
        for s, r in sorted(results.items()):
            print(f"  {r['state_label']:<10} {r['pct_time_in_state']:>7.1f}% "
                  f"{r['mean_run_length']:>9.2f} "
                  f"{r['mean_move_2plus_pts']:>14.1f} "
                  f"{r['ratio_vs_roundtrip']:>7.2f}x "
                  f"{r['viable']:>7}")

        if entry:
            print(f"\n  Entradas a estado HIGH: {entry.get('n_high_entries', 0)}")
            print(f"  % que viene de MED-HIGH: {entry.get('pct_from_med_high', 0):.1f}%")

        # acumular rows para CSV
        for s, r in results.items():
            row = {'symbol': symbol, 'timeframe': tf, **r}
            row.update({f'entry_{k}': v for k, v in entry.items() if not isinstance(v, dict)})
            all_rows.append(row)

    # guardar
    out = pd.DataFrame(all_rows)
    out_path = os.path.join(result_dir, 'fase1_hmm_runs.csv')
    out.to_csv(out_path, index=False)
    print(f"\n\nResultados → {out_path}")

    print(f"\n── Resumen: estados VIABLES (ratio > {MIN_RATIO}x) ──")
    viable = out[out['viable'] == 'SI'][['symbol','timeframe','state_label',
                                          'pct_time_in_state','mean_move_2plus_pts',
                                          'ratio_vs_roundtrip','pct_runs_viable']]
    if len(viable) > 0:
        print(viable.to_string(index=False))
    else:
        print("  Ningún estado supera el ratio mínimo con el spread actual.")
        print(f"  Spread de {SPREAD_POINTS} pts ({ROUND_TRIP_POINTS} round-trip) es demasiado alto para M5/M15.")
        print(f"  Considerar: estrategia por régimen en H1/H4 o negociar spread con broker.")
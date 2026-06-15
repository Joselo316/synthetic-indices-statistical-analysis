"""
Fase 1 — Medición de spread real y tamaño del efecto
Objetivo: determinar si la ventaja estadística de TrendX 1800 supera
          los costos reales de trading (spread + nivel de stops 132 puntos)
"""

import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ── constantes del broker (de especificaciones MT5) ──────────────────────────
STOP_LEVEL_POINTS = 132    # distancia mínima SL/TP en puntos
DIGITS             = 2     # decimales del precio
POINT              = 10 ** (-DIGITS)  # 0.01
STOP_LEVEL_PRICE   = STOP_LEVEL_POINTS * POINT  # 1.32 unidades
SWAP_USD_PER_DAY   = -2.0  # por lote, largo y corto

# ── carga ────────────────────────────────────────────────────────────────────
def load_csv(filepath):
    df = pd.read_csv(filepath, encoding='utf-16-le', header=None,
                     names=['datetime','open','high','low','close','vol','spread'])
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y.%m.%d %H:%M')
    df = df.set_index('datetime')
    return df

# ── análisis de spread ────────────────────────────────────────────────────────
def analyze_spread(df):
    """
    El spread en MT5 se guarda en PUNTOS (no en precio).
    Convertimos a precio: spread_price = spread_points * POINT
    """
    sp = df['spread']
    sp_price = sp * POINT

    return {
        'spread_points_mean':   round(sp.mean(), 2),
        'spread_points_median': round(sp.median(), 2),
        'spread_points_p95':    round(sp.quantile(0.95), 2),
        'spread_points_max':    round(sp.max(), 2),
        'spread_price_mean':    round(sp_price.mean(), 4),
        'spread_price_median':  round(sp_price.median(), 4),
        'spread_pct_of_close':  round((sp_price / df['close']).mean() * 100, 4),
        # costo de ida+vuelta (open + close)
        'round_trip_points':    round(sp.mean() * 2, 2),
        'round_trip_price':     round(sp_price.mean() * 2, 4),
    }

# ── tamaño del efecto — rachas de dirección ──────────────────────────────────
def analyze_runs(df):
    """
    Mide el tamaño real de las rachas de dirección detectadas en Bloque A.
    Una racha = secuencia de retornos del mismo signo consecutivos.
    Reporta: longitud media, movimiento de precio acumulado, ratio vs spread.
    """
    returns  = df['close'].diff()
    signs    = np.sign(returns.dropna())
    prices   = df['close'].reindex(signs.index)
    spreads  = df['spread'].reindex(signs.index) * POINT

    # detectar rachas
    runs = []
    i = 0
    vals = signs.values
    price_vals = prices.values
    spread_vals = spreads.values

    while i < len(vals):
        if vals[i] == 0:
            i += 1
            continue
        j = i + 1
        while j < len(vals) and vals[j] == vals[i]:
            j += 1
        length = j - i
        direction = int(vals[i])
        price_move = abs(price_vals[j-1] - price_vals[i]) if j < len(price_vals) else 0
        avg_spread = spread_vals[i:j].mean()
        runs.append({
            'length':      length,
            'direction':   direction,
            'price_move':  price_move,
            'avg_spread':  avg_spread,
            'ratio':       price_move / (avg_spread * 2) if avg_spread > 0 else 0
        })
        i = j

    runs_df = pd.DataFrame(runs)

    # filtrar rachas mínimas (≥ 2 barras para ser relevantes)
    long_runs = runs_df[runs_df['length'] >= 2]

    return {
        'total_runs':              len(runs_df),
        'mean_run_length':         round(runs_df['length'].mean(), 2),
        'median_run_length':       round(runs_df['length'].median(), 2),
        'pct_runs_gte_2':          round((runs_df['length'] >= 2).mean() * 100, 2),
        'pct_runs_gte_3':          round((runs_df['length'] >= 3).mean() * 100, 2),
        'pct_runs_gte_5':          round((runs_df['length'] >= 5).mean() * 100, 2),
        'mean_price_move_all':     round(runs_df['price_move'].mean(), 4),
        'mean_price_move_2plus':   round(long_runs['price_move'].mean(), 4) if len(long_runs) > 0 else 0,
        'mean_ratio_vs_spread':    round(long_runs['ratio'].mean(), 2) if len(long_runs) > 0 else 0,
        'pct_runs_viable':         round((long_runs['ratio'] > 1.5).mean() * 100, 2) if len(long_runs) > 0 else 0,
    }

# ── viabilidad del nivel de stops ────────────────────────────────────────────
def analyze_stop_level(df):
    """
    El nivel de stops mínimo es 132 puntos = 1.32 precio.
    ¿Cuántas velas M5 necesita el precio para moverse esa distancia?
    ¿Qué % de rachas superan ese umbral?
    """
    returns_abs = df['close'].diff().abs().dropna()
    cum_move    = df['close'].diff().abs().rolling(5).sum().dropna()

    # ¿en cuántas barras se mueve 132 puntos en promedio?
    mean_move_per_bar = returns_abs.mean()
    bars_to_stop      = STOP_LEVEL_PRICE / mean_move_per_bar if mean_move_per_bar > 0 else np.nan

    # distribución de movimientos acumulados
    pct_1bar_exceeds  = (returns_abs > STOP_LEVEL_PRICE).mean() * 100
    pct_5bar_exceeds  = (cum_move > STOP_LEVEL_PRICE).mean() * 100

    # movimiento típico por vela
    move_p25 = returns_abs.quantile(0.25)
    move_p50 = returns_abs.quantile(0.50)
    move_p75 = returns_abs.quantile(0.75)
    move_p95 = returns_abs.quantile(0.95)

    return {
        'stop_level_price':        STOP_LEVEL_PRICE,
        'mean_move_per_bar':       round(mean_move_per_bar, 4),
        'bars_to_cover_stop':      round(bars_to_stop, 1),
        'pct_1bar_exceeds_stop':   round(pct_1bar_exceeds, 2),
        'pct_5bar_exceeds_stop':   round(pct_5bar_exceeds, 2),
        'move_p25':                round(move_p25, 4),
        'move_p50':                round(move_p50, 4),
        'move_p75':                round(move_p75, 4),
        'move_p95':                round(move_p95, 4),
        'stop_viable':             'SI' if pct_5bar_exceeds > 30 else 'NO',
    }

# ── análisis por timeframe ────────────────────────────────────────────────────
def analyze_file(filepath):
    df  = load_csv(filepath)
    res = {}
    res.update(analyze_spread(df))
    res.update(analyze_runs(df))
    res.update(analyze_stop_level(df))
    res['n_obs'] = len(df)
    return res

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # foco: TrendX 1800 en todos los timeframes + SwitchX 1800 M5
    TARGET_FILES = [
        'TrendX 1800M5.csv',
        'TrendX 1800M15.csv',
        'TrendX 1800M30.csv',
        'TrendX 1800H1.csv',
        'TrendX 1800H4.csv',
        'SwitchX 1800M5.csv',
        'SwitchX 1800M15.csv',
    ]

    data_dir   = "./data"
    result_dir = "./results"
    os.makedirs(result_dir, exist_ok=True)

    available = os.listdir(data_dir)
    files = [f for f in TARGET_FILES if f in available]
    print(f"Archivos a procesar: {len(files)}\n")

    rows = []
    for i, f in enumerate(files, 1):
        print(f"[{i:02d}/{len(files)}] {f} ...", end=' ', flush=True)
        try:
            res = analyze_file(os.path.join(data_dir, f))
            name = f.replace('.csv', '')
            parts = name.rsplit(' ', 1) if ' ' in name else [name, '']
            symbol_part = parts[0]
            tf_part = ''.join(filter(lambda c: c.isalpha() or c.isdigit(), parts[1])) if len(parts) > 1 else ''
            import re
            m = re.match(r'^(.+?)\s+(\d+)([A-Z]\d*[A-Z]?[\d]*)$', name)
            if m:
                res['symbol'] = m.group(1) + ' ' + m.group(2)
                res['timeframe'] = m.group(3)
            else:
                res['symbol'] = name
                res['timeframe'] = 'UNKNOWN'
            rows.append(res)

            sp   = res['spread_points_mean']
            rt   = res['round_trip_points']
            ratio = res['mean_ratio_vs_spread']
            stop = res['stop_viable']
            bars = res['bars_to_cover_stop']
            print(f"OK | spread={sp:.1f}pts | round_trip={rt:.1f}pts | ratio={ratio:.2f}x | stop_viable={stop} | bars_to_stop={bars}")
        except Exception as e:
            print(f"ERROR: {e}")

    out = pd.DataFrame(rows)

    # reordenar columnas
    first_cols = ['symbol','timeframe','n_obs',
                  'spread_points_mean','spread_points_median','spread_points_p95',
                  'spread_price_mean','round_trip_points','round_trip_price','spread_pct_of_close',
                  'total_runs','mean_run_length','median_run_length',
                  'pct_runs_gte_2','pct_runs_gte_3','pct_runs_gte_5',
                  'mean_price_move_all','mean_price_move_2plus',
                  'mean_ratio_vs_spread','pct_runs_viable',
                  'stop_level_price','mean_move_per_bar','bars_to_cover_stop',
                  'pct_1bar_exceeds_stop','pct_5bar_exceeds_stop',
                  'move_p25','move_p50','move_p75','move_p95','stop_viable']
    out = out[[c for c in first_cols if c in out.columns]]

    out_path = os.path.join(result_dir, 'fase1_spread_effect.csv')
    out.to_csv(out_path, index=False)

    print(f"\n{'='*70}")
    print(f"Resultados → {out_path}")

    print(f"\n── Spread real por instrumento ──")
    print(out[['symbol','timeframe','spread_points_mean','round_trip_points',
               'spread_pct_of_close']].to_string(index=False))

    print(f"\n── Tamaño del efecto vs spread ──")
    print(out[['symbol','timeframe','mean_run_length','mean_price_move_2plus',
               'mean_ratio_vs_spread','pct_runs_viable']].to_string(index=False))

    print(f"\n── Viabilidad nivel de stops (132 puntos) ──")
    print(out[['symbol','timeframe','bars_to_cover_stop',
               'pct_5bar_exceeds_stop','stop_viable']].to_string(index=False))

    print(f"\n── Conclusión ──")
    for _, row in out.iterrows():
        viable = ratio > 1.5 and row['stop_viable'] == 'SI'
        print(f"{row['symbol']} {row['timeframe']}: "
              f"ratio={row['mean_ratio_vs_spread']:.2f}x spread | "
              f"stop={'viable' if row['stop_viable']=='SI' else 'PROBLEMATICO'} | "
              f"{'✓ VIABLE' if viable else '✗ REVISAR'}")
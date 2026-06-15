"""
Fase 1 — Backtesting estrategia HMM
Instrumento: TrendX 1800 H1 (primario) + M15/M30 (secundarios)
Lógica: entrar en dirección de racha cuando HMM en estado HIGH o MED-HIGH
        salir cuando cambia dirección o cambia a estado LOW
"""

import os, re
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── constantes del broker ─────────────────────────────────────────────────────
SPREAD_POINTS     = 44
SPREAD_PRICE      = SPREAD_POINTS * 0.01   # 0.44
COMMISSION        = 0.0                     # ajustar si hay comisión
STOP_LEVEL_PTS    = 132                     # mínimo del broker
STOP_LEVEL_PRICE  = STOP_LEVEL_PTS * 0.01  # 1.32
LOT_SIZE          = 1.0
SWAP_PER_BAR_H1   = -2.0 / 24              # -2 USD/día ÷ 24 horas

# ── parámetros de estrategia (optimizables) ───────────────────────────────────
ENTRY_STATES      = [2, 3]    # MED-HIGH=2, HIGH=3 (ordenados por volatilidad)
MIN_RUN_LENGTH    = 2         # mínimo de barras en racha antes de entrar
SL_MULTIPLIER     = 3.0       # SL = media de movimiento × multiplicador
TP_MULTIPLIER     = 6.0       # TP = media de movimiento × multiplicador
MAX_BARS_IN_TRADE = 20        # salida forzada si no toca SL/TP
HMM_WINDOW        = 20        # ventana para features HMM

# ── carga ────────────────────────────────────────────────────────────────────
def load_csv(filepath):
    df = pd.read_csv(filepath, encoding='utf-16-le', header=None,
                     names=['datetime','open','high','low','close','vol','spread'])
    df['datetime'] = pd.to_datetime(df['datetime'], format='%Y.%m.%d %H:%M')
    return df.set_index('datetime')[['open','high','low','close']]

# ── HMM ──────────────────────────────────────────────────────────────────────
def build_features(df, window=HMM_WINDOW):
    returns = df['close'].pct_change()
    f = pd.DataFrame(index=df.index)
    f['vol_roll']  = returns.rolling(window).std()
    f['vol_abs']   = returns.abs()
    f['vol_range'] = (df['high'] - df['low']) / df['close']
    f['vol_accel'] = f['vol_roll'].diff()
    return f.dropna()

def fit_hmm(df, n_states=4, train_pct=0.6):
    """
    Ajusta HMM solo sobre datos de entrenamiento (primeros 60%).
    Predice estados sobre datos completos para evitar lookahead bias.
    """
    features  = build_features(df)
    scaler    = StandardScaler()
    X         = scaler.fit_transform(features)

    # split train/test
    n_train   = int(len(X) * train_pct)
    X_train   = X[:n_train]

    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type='full',
        n_iter=500,
        random_state=42,
        tol=1e-6
    )
    model.fit(X_train)

    # predecir sobre todos los datos
    states_raw = model.predict(X)

    # reordenar estados por volatilidad (0=LOW, 3=HIGH)
    state_vols = {}
    for s in range(n_states):
        mask = states_raw == s
        if mask.sum() > 0:
            state_vols[s] = features['vol_roll'].values[mask].mean()
    order = sorted(state_vols, key=state_vols.get)
    remap = {old: new for new, old in enumerate(order)}
    states = np.array([remap[s] for s in states_raw])

    state_series = pd.Series(states, index=features.index, name='hmm_state')
    return state_series, model, n_train

# ── señales de entrada ────────────────────────────────────────────────────────
def generate_signals(df, state_series):
    """
    Señal de entrada:
    1. HMM en estado ENTRY_STATES (MED-HIGH o HIGH)
    2. Racha de dirección de al menos MIN_RUN_LENGTH barras
    3. No hay posición abierta

    Retorna DataFrame con columna 'signal': 1=long, -1=short, 0=neutral
    """
    aligned   = df.reindex(state_series.index)
    returns   = aligned['close'].diff()
    signs     = np.sign(returns)
    states    = state_series

    signals   = pd.Series(0, index=aligned.index)
    run_len   = pd.Series(0, index=aligned.index)

    # calcular longitud de racha actual en cada barra
    cur_sign  = 0
    cur_len   = 0
    for i in range(len(signs)):
        s = signs.iloc[i]
        if s == cur_sign and s != 0:
            cur_len += 1
        else:
            cur_sign = s
            cur_len  = 1
        run_len.iloc[i] = cur_len if s != 0 else 0

    # señal: racha ≥ MIN_RUN_LENGTH Y estado en ENTRY_STATES
    for i in range(len(aligned)):
        state = states.iloc[i]
        rl    = run_len.iloc[i]
        s     = signs.iloc[i]
        if state in ENTRY_STATES and rl >= MIN_RUN_LENGTH and s != 0:
            signals.iloc[i] = int(s)

    return signals, run_len

# ── backtesting ───────────────────────────────────────────────────────────────
def run_backtest(df, state_series, train_idx):
    """
    Backtest walk-forward: solo opera en datos de test (post train_idx).
    Simula ejecución barra a barra con spread real.
    """
    signals, run_len = generate_signals(df, state_series)

    # alinear todo al mismo índice
    price   = df['close'].reindex(state_series.index)
    high    = df['high'].reindex(state_series.index)
    low     = df['low'].reindex(state_series.index)
    states  = state_series

    trades      = []
    in_trade    = False
    entry_price = 0
    direction   = 0
    sl_price    = 0
    tp_price    = 0
    entry_bar   = 0
    bars_in_trade = 0

    # solo testear en datos post-entrenamiento
    test_start  = train_idx
    all_indices = list(range(len(price)))

    # calcular ATR-like para SL/TP dinámicos
    atr = (df['high'] - df['low']).reindex(state_series.index).rolling(14).mean()

    for i in all_indices[test_start:]:
        if i >= len(price) - 1:
            break

        bar_time  = price.index[i]
        bar_close = price.iloc[i]
        bar_high  = high.iloc[i]
        bar_low   = low.iloc[i]
        bar_atr   = atr.iloc[i] if not np.isnan(atr.iloc[i]) else STOP_LEVEL_PRICE

        # gestión de posición abierta
        if in_trade:
            bars_in_trade += 1
            hit_sl = (direction == 1  and bar_low  <= sl_price) or \
                     (direction == -1 and bar_high >= sl_price)
            hit_tp = (direction == 1  and bar_high >= tp_price) or \
                     (direction == -1 and bar_low  <= tp_price)
            timeout = bars_in_trade >= MAX_BARS_IN_TRADE
            state_exit = states.iloc[i] not in ENTRY_STATES

            if hit_sl or hit_tp or timeout or state_exit:
                if hit_tp:
                    exit_price = tp_price
                    exit_reason = 'TP'
                elif hit_sl:
                    exit_price = sl_price
                    exit_reason = 'SL'
                elif state_exit:
                    exit_price = bar_close - direction * SPREAD_PRICE / 2
                    exit_reason = 'STATE_EXIT'
                else:
                    exit_price = bar_close - direction * SPREAD_PRICE / 2
                    exit_reason = 'TIMEOUT'

                pnl_pts = direction * (exit_price - entry_price) / 0.01 - SPREAD_POINTS
                swap    = SWAP_PER_BAR_H1 * bars_in_trade

                trades.append({
                    'entry_time':   entry_bar,
                    'exit_time':    bar_time,
                    'direction':    'LONG' if direction == 1 else 'SHORT',
                    'entry_price':  entry_price,
                    'exit_price':   exit_price,
                    'exit_reason':  exit_reason,
                    'bars_held':    bars_in_trade,
                    'pnl_pts':      round(pnl_pts, 2),
                    'pnl_usd':      round(pnl_pts * 0.01 * LOT_SIZE + swap, 2),
                    'hmm_state':    int(states.iloc[entry_bar_idx]),
                })
                in_trade = False
                continue

        # buscar nueva entrada
        if not in_trade:
            sig = signals.iloc[i]
            if sig != 0:
                # precio de entrada con spread
                entry_price = bar_close + sig * SPREAD_PRICE / 2
                direction   = sig

                # SL/TP basado en ATR con mínimo del broker
                sl_dist = max(bar_atr * SL_MULTIPLIER, STOP_LEVEL_PRICE)
                tp_dist = max(bar_atr * TP_MULTIPLIER, STOP_LEVEL_PRICE * 2)

                sl_price = entry_price - direction * sl_dist
                tp_price = entry_price + direction * tp_dist

                in_trade      = True
                bars_in_trade = 0
                entry_bar     = bar_time
                entry_bar_idx = i

    return pd.DataFrame(trades)

# ── métricas de performance ───────────────────────────────────────────────────
def calc_metrics(trades_df, n_test_bars):
    if len(trades_df) == 0:
        return {}

    wins      = trades_df[trades_df['pnl_pts'] > 0]
    losses    = trades_df[trades_df['pnl_pts'] <= 0]
    total_pnl = trades_df['pnl_pts'].sum()
    equity    = trades_df['pnl_pts'].cumsum()

    # drawdown
    peak      = equity.cummax()
    drawdown  = equity - peak
    max_dd    = drawdown.min()

    # Sharpe (anualizado, asumiendo ~252 días de trading)
    pnl_std   = trades_df['pnl_pts'].std()
    sharpe    = (trades_df['pnl_pts'].mean() / pnl_std * np.sqrt(252)) if pnl_std > 0 else 0

    # profit factor
    gross_win  = wins['pnl_pts'].sum() if len(wins) > 0 else 0
    gross_loss = abs(losses['pnl_pts'].sum()) if len(losses) > 0 else 1
    pf         = gross_win / gross_loss if gross_loss > 0 else np.inf

    return {
        'n_trades':        len(trades_df),
        'win_rate':        round(len(wins) / len(trades_df) * 100, 2),
        'total_pnl_pts':   round(total_pnl, 2),
        'mean_pnl_pts':    round(trades_df['pnl_pts'].mean(), 2),
        'max_win_pts':     round(trades_df['pnl_pts'].max(), 2),
        'max_loss_pts':    round(trades_df['pnl_pts'].min(), 2),
        'profit_factor':   round(pf, 2),
        'sharpe':          round(sharpe, 2),
        'max_drawdown_pts':round(max_dd, 2),
        'avg_bars_held':   round(trades_df['bars_held'].mean(), 2),
        'trades_per_100bars': round(len(trades_df) / n_test_bars * 100, 2),
        'exit_tp_pct':     round((trades_df['exit_reason'] == 'TP').mean() * 100, 2),
        'exit_sl_pct':     round((trades_df['exit_reason'] == 'SL').mean() * 100, 2),
        'exit_state_pct':  round((trades_df['exit_reason'] == 'STATE_EXIT').mean() * 100, 2),
        'exit_timeout_pct':round((trades_df['exit_reason'] == 'TIMEOUT').mean() * 100, 2),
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
    trades_dir = "./results/trades"
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(trades_dir, exist_ok=True)

    available = os.listdir(data_dir)
    files     = [f for f in TARGET_FILES if f in available]

    print(f"Spread: {SPREAD_POINTS} pts | SL: {SL_MULTIPLIER}×ATR | TP: {TP_MULTIPLIER}×ATR")
    print(f"Estados de entrada: {ENTRY_STATES} (MED-HIGH=2, HIGH=3)")
    print(f"Mínimo de barras en racha: {MIN_RUN_LENGTH}\n")

    summary_rows = []

    for f in files:
        m = re.match(r'^(.+?)\s+(\d+)([A-Z]\d*[A-Z]?[\d]*)\.csv$', f)
        symbol = m.group(1) + ' ' + m.group(2) if m else f
        tf     = m.group(3) if m else 'UNKNOWN'

        print(f"\n{'='*60}")
        print(f"{symbol} {tf}")

        df = load_csv(os.path.join(data_dir, f))

        print("  Ajustando HMM (train 60%)...", end=' ', flush=True)
        state_series, model, train_idx = fit_hmm(df, n_states=4, train_pct=0.6)
        n_test_bars = len(state_series) - train_idx
        print(f"OK | train={train_idx} bars | test={n_test_bars} bars")

        print("  Corriendo backtest...", end=' ', flush=True)
        trades_df = run_backtest(df, state_series, train_idx)
        print(f"OK | {len(trades_df)} operaciones")

        if len(trades_df) > 0:
            metrics = calc_metrics(trades_df, n_test_bars)

            print(f"\n  Trades:        {metrics['n_trades']}")
            print(f"  Win rate:      {metrics['win_rate']}%")
            print(f"  Profit Factor: {metrics['profit_factor']}")
            print(f"  Sharpe:        {metrics['sharpe']}")
            print(f"  Total PnL:     {metrics['total_pnl_pts']} pts")
            print(f"  Max Drawdown:  {metrics['max_drawdown_pts']} pts")
            print(f"  Salidas → TP: {metrics['exit_tp_pct']}% | SL: {metrics['exit_sl_pct']}% | State: {metrics['exit_state_pct']}%")

            # guardar trades
            trades_path = os.path.join(trades_dir, f.replace('.csv', '_trades.csv'))
            trades_df.to_csv(trades_path, index=False)

            row = {'symbol': symbol, 'timeframe': tf, **metrics}
            summary_rows.append(row)
        else:
            print("  Sin operaciones generadas.")

    # resumen
    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary_path = os.path.join(result_dir, 'fase1_backtest_summary.csv')
        summary.to_csv(summary_path, index=False)

        print(f"\n\n{'='*60}")
        print("RESUMEN BACKTEST")
        print(summary[['symbol','timeframe','n_trades','win_rate',
                        'profit_factor','sharpe','total_pnl_pts',
                        'max_drawdown_pts']].to_string(index=False))
        print(f"\nResultados → {summary_path}")
        print(f"Trades detallados → {trades_dir}/")
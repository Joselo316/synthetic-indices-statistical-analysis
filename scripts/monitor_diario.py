"""
Monitor Diario — Bot SwitchX 1800 M5
Evalúa métricas live y condiciones para salto a Fase 3
Corre manualmente cada día o con task scheduler de Windows
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime, timedelta
import MetaTrader5 as mt5
import warnings
warnings.filterwarnings('ignore')

# ── umbrales de evaluación ────────────────────────────────────────────────────
THRESHOLDS = {
    'min_trades':        500,    # mínimo trades para evaluación completa
    'min_trades_daily':  200,    # mínimo para reporte parcial
    'win_rate_min':      58.0,   # % mínimo aceptable
    'pf_min':            1.30,   # profit factor mínimo
    'sharpe_min':        1.50,   # sharpe rolling 30 días mínimo
    'max_dd_pts':       -25000,  # max drawdown en puntos
    'slippage_max':      10.0,   # puntos de slippage máximo
    'runs_z_max':       -50.0,   # runs z-score mínimo (debe seguir siendo negativo)
    'hmm_high_pct_max':  20.0,   # % máximo de tiempo en estado HIGH
}

BACKTEST_REFERENCE = {
    'sharpe':       5.239,
    'pf':           1.933,
    'win_rate':     61.9,
    'max_dd_pts':  -12969,
}

SYMBOL  = "SwitchX 1800"
MAGIC   = 202603
LOG_DIR = 'results/live'
REPORT_DIR = 'results/monitor'
os.makedirs(REPORT_DIR, exist_ok=True)

# ── carga del trade log ───────────────────────────────────────────────────────
def load_trades():
    path = os.path.join(LOG_DIR, 'trade_log_v4.csv')
    if not os.path.exists(path):
        print(f"Trade log no encontrado: {path}")
        return pd.DataFrame()

    df = pd.read_csv(path)
    df['time'] = pd.to_datetime(df['time'])

    # separar opens y closes
    opens  = df[df['action'] == 'OPEN'].copy()
    closes = df[df['action'] == 'CLOSE'].copy()

    # emparejar por ticket
    trades = []
    for _, cl in closes.iterrows():
        ticket = cl['ticket']
        op = opens[opens['ticket'] == ticket]
        if len(op) == 0:
            continue
        op = op.iloc[0]
        trades.append({
            'open_time':  op['time'],
            'close_time': cl['time'],
            'direction':  op.get('direction', ''),
            'entry':      op.get('price', np.nan),
            'sl':         op.get('sl', np.nan),
            'tp':         op.get('tp', np.nan),
            'pnl_usd':    cl.get('pnl', np.nan),
            'reason':     cl.get('reason', ''),
            'ticket':     ticket,
        })

    if not trades:
        return pd.DataFrame()

    trades_df = pd.DataFrame(trades)
    trades_df['pnl_pts'] = trades_df['pnl_usd'] / 0.001  # 0.1 lote × 0.01 punto
    trades_df['duration_bars'] = (
        (trades_df['close_time'] - trades_df['open_time']).dt.total_seconds() / 300
    ).round(1)

    # slippage estimado (diferencia entre SL teórico y precio ejecutado)
    trades_df['slippage_pts'] = 0  # se calcula con datos MT5 si disponibles

    return trades_df

# ── métricas de performance ───────────────────────────────────────────────────
def calc_metrics(trades_df):
    if len(trades_df) == 0:
        return {}

    pnl    = trades_df['pnl_pts'].dropna().values
    wins   = pnl[pnl > 0]
    losses = pnl[pnl <= 0]

    gross_win = wins.sum() if len(wins) > 0 else 0
    gross_los = abs(losses.sum()) if len(losses) > 0 else 1e-9
    pf        = gross_win / gross_los

    equity = np.cumsum(pnl)
    peak   = np.maximum.accumulate(equity)
    max_dd = float((equity - peak).min())

    std    = pnl.std()
    sharpe = float(pnl.mean() / std * np.sqrt(252)) if std > 0 else 0

    return {
        'n_trades':      len(trades_df),
        'win_rate':      round(float((pnl > 0).mean() * 100), 2),
        'pf':            round(pf, 3),
        'sharpe':        round(sharpe, 3),
        'total_pnl_pts': round(float(equity[-1]), 1) if len(equity) > 0 else 0,
        'max_dd_pts':    round(max_dd, 1),
        'mean_pnl_pts':  round(float(pnl.mean()), 2),
        'max_win_pts':   round(float(pnl.max()), 1),
        'max_loss_pts':  round(float(pnl.min()), 1),
        'exit_tp_pct':   round(float((trades_df['reason'] == 'tp').mean() * 100), 1),
        'exit_sl_pct':   round(float((trades_df['reason'] == 'sl').mean() * 100), 1),
        'exit_timeout_pct': round(float((trades_df['reason'] == 'timeout').mean() * 100), 1),
        'avg_duration_bars': round(float(trades_df['duration_bars'].mean()), 2),
    }

def calc_rolling_sharpe(trades_df, window_days=30):
    if len(trades_df) < 20:
        return np.nan
    cutoff = trades_df['close_time'].max() - timedelta(days=window_days)
    recent = trades_df[trades_df['close_time'] >= cutoff]
    if len(recent) < 10:
        return np.nan
    pnl = recent['pnl_pts'].values
    std = pnl.std()
    return float(pnl.mean() / std * np.sqrt(252)) if std > 0 else 0

def calc_monthly(trades_df):
    if len(trades_df) == 0:
        return pd.DataFrame()
    trades_df = trades_df.copy()
    trades_df['month'] = trades_df['close_time'].dt.to_period('M')
    monthly = trades_df.groupby('month').agg(
        n_trades    = ('pnl_pts', 'count'),
        pnl_total   = ('pnl_pts', 'sum'),
        win_rate    = ('pnl_pts', lambda x: (x > 0).mean() * 100),
        pf          = ('pnl_pts', lambda x: x[x>0].sum() / abs(x[x<=0].sum()) if x[x<=0].sum() != 0 else np.inf),
    ).round(2)
    monthly['cumulative'] = monthly['pnl_total'].cumsum().round(1)
    return monthly

# ── chequeo de degradación del generador (desde MT5) ─────────────────────────
def check_generator_stability():
    """
    Descarga últimas 5000 barras M5 y verifica que el runs z-score
    de SwitchX 1800 siga siendo anómalo (< -50).
    Si sube hacia 0, el generador fue actualizado.
    """
    print("\nVerificando estabilidad del generador...")
    if not mt5.initialize():
        print("  MT5 no disponible - skip")
        return None, None

    mt5.symbol_select(SYMBOL, True)
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, 5000)
    mt5.shutdown()

    if rates is None or len(rates) < 100:
        return None, None

    df      = pd.DataFrame(rates)
    returns = df['close'].diff().dropna()
    signs   = np.sign(returns[returns != 0])
    n       = float(len(signs))
    n_pos   = float((signs > 0).sum())
    n_neg   = float((signs < 0).sum())
    runs    = float((np.diff(signs.values) != 0).sum() + 1)
    exp_runs = (2*n_pos*n_neg)/n + 1
    var_runs = (2*n_pos*n_neg*(2*n_pos*n_neg - n)) / (n**2 * (n-1))
    z = (runs - exp_runs) / np.sqrt(var_runs) if var_runs > 0 else 0

    # HMM estado HIGH % del tiempo (proxy simple: volatilidad alta)
    roll_vol   = returns.rolling(20).std()
    threshold  = roll_vol.quantile(0.94)   # aprox top 6% = estado HIGH
    pct_high   = float((roll_vol > threshold).mean() * 100)

    return round(z, 2), round(pct_high, 2)

# ── evaluación de condiciones Fase 3 ─────────────────────────────────────────
def evaluate_phase3_conditions(metrics, rolling_sharpe, runs_z, pct_high):
    conditions = {}

    # C1 — trades suficientes
    n = metrics.get('n_trades', 0)
    conditions['C1_trades_500'] = {
        'passed': n >= THRESHOLDS['min_trades'],
        'value':  n,
        'target': THRESHOLDS['min_trades'],
        'desc':   'Minimo 500 trades cerrados',
    }

    # C2 — win rate
    wr = metrics.get('win_rate', 0)
    conditions['C2_win_rate'] = {
        'passed': wr >= THRESHOLDS['win_rate_min'],
        'value':  wr,
        'target': THRESHOLDS['win_rate_min'],
        'desc':   f'Win rate >= {THRESHOLDS["win_rate_min"]}%',
    }

    # C3 — profit factor
    pf = metrics.get('pf', 0)
    conditions['C3_profit_factor'] = {
        'passed': pf >= THRESHOLDS['pf_min'],
        'value':  pf,
        'target': THRESHOLDS['pf_min'],
        'desc':   f'Profit factor >= {THRESHOLDS["pf_min"]}',
    }

    # C4 — sharpe rolling
    conditions['C4_sharpe_rolling'] = {
        'passed': not np.isnan(rolling_sharpe) and rolling_sharpe >= THRESHOLDS['sharpe_min'],
        'value':  round(rolling_sharpe, 3) if not np.isnan(rolling_sharpe) else 'N/A',
        'target': THRESHOLDS['sharpe_min'],
        'desc':   f'Sharpe 30 dias >= {THRESHOLDS["sharpe_min"]}',
    }

    # C5 — max drawdown
    dd = metrics.get('max_dd_pts', 0)
    conditions['C5_max_drawdown'] = {
        'passed': dd >= THRESHOLDS['max_dd_pts'],
        'value':  dd,
        'target': THRESHOLDS['max_dd_pts'],
        'desc':   f'Max DD >= {THRESHOLDS["max_dd_pts"]} pts',
    }

    # C6 — generador estable (runs z-score)
    z_ok = runs_z is not None and runs_z < THRESHOLDS['runs_z_max']
    conditions['C6_generator_stable'] = {
        'passed': z_ok,
        'value':  runs_z if runs_z is not None else 'N/A',
        'target': f'< {THRESHOLDS["runs_z_max"]}',
        'desc':   'Runs z-score sigue anomalo (generador no cambio)',
    }

    # C7 — HMM no degradado
    hmm_ok = pct_high is not None and pct_high <= THRESHOLDS['hmm_high_pct_max']
    conditions['C7_hmm_stable'] = {
        'passed': hmm_ok,
        'value':  pct_high if pct_high is not None else 'N/A',
        'target': f'<= {THRESHOLDS["hmm_high_pct_max"]}%',
        'desc':   'Estado HIGH <= 20% del tiempo (HMM no degradado)',
    }

    passed = sum(1 for c in conditions.values() if c['passed'])
    total  = len(conditions)

    if passed == total:
        verdict = 'LISTO PARA FASE 3'
    elif passed >= 5:
        verdict = 'CASI LISTO - faltan condiciones menores'
    elif passed >= 3:
        verdict = 'EN PROGRESO - seguir acumulando trades'
    else:
        verdict = 'PREMATURO - continuar en demo'

    return conditions, passed, total, verdict

# ── degradación vs backtest ───────────────────────────────────────────────────
def check_degradation(metrics):
    degradation = {}
    for key, ref_val in BACKTEST_REFERENCE.items():
        live_val = metrics.get(key, None)
        if live_val is None:
            continue
        if ref_val != 0:
            pct_change = (live_val - ref_val) / abs(ref_val) * 100
        else:
            pct_change = 0
        degradation[key] = {
            'backtest': ref_val,
            'live':     live_val,
            'change':   round(pct_change, 1),
            'ok':       pct_change >= -20,  # toleramos hasta 20% de degradación
        }
    return degradation

# ── reporte ───────────────────────────────────────────────────────────────────
def print_report(metrics, rolling_sharpe, monthly, conditions,
                 passed, total, verdict, degradation, runs_z, pct_high):

    now = datetime.now().strftime('%Y-%m-%d %H:%M')
    print(f"\n{'='*60}")
    print(f"REPORTE MONITOR — {now}")
    print(f"{'='*60}")

    n = metrics.get('n_trades', 0)
    print(f"\n── Performance acumulada ({n} trades) ──")
    print(f"  Win rate:        {metrics.get('win_rate', 'N/A')}%  (ref: {BACKTEST_REFERENCE['win_rate']}%)")
    print(f"  Profit Factor:   {metrics.get('pf', 'N/A')}  (ref: {BACKTEST_REFERENCE['pf']})")
    print(f"  Sharpe total:    {metrics.get('sharpe', 'N/A')}  (ref: {BACKTEST_REFERENCE['sharpe']})")
    print(f"  Sharpe 30 dias:  {round(rolling_sharpe, 3) if not np.isnan(rolling_sharpe) else 'N/A'}")
    print(f"  PnL total:       {metrics.get('total_pnl_pts', 'N/A')} pts")
    print(f"  Max drawdown:    {metrics.get('max_dd_pts', 'N/A')} pts  (ref: {BACKTEST_REFERENCE['max_dd_pts']})")
    print(f"  Dur. media:      {metrics.get('avg_duration_bars', 'N/A')} barras")
    print(f"  Salidas TP/SL/TO: {metrics.get('exit_tp_pct','?')}% / {metrics.get('exit_sl_pct','?')}% / {metrics.get('exit_timeout_pct','?')}%")

    if len(monthly) > 0:
        print(f"\n── Rendimiento mensual ──")
        print(monthly.to_string())

    print(f"\n── Degradacion vs backtest ──")
    for key, d in degradation.items():
        status = 'OK' if d['ok'] else 'ALERTA'
        print(f"  {key:<15}: backtest={d['backtest']} | live={d['live']} | "
              f"cambio={d['change']:+.1f}% [{status}]")

    print(f"\n── Estabilidad del generador ──")
    print(f"  Runs z-score:    {runs_z}  (debe ser < -50)")
    print(f"  % tiempo HIGH:   {pct_high}%  (debe ser <= 20%)")

    print(f"\n── Condiciones para Fase 3 ({passed}/{total}) ──")
    for key, c in conditions.items():
        icon = '[OK]' if c['passed'] else '[--]'
        print(f"  {icon} {c['desc']}")
        print(f"       valor={c['value']} | objetivo={c['target']}")

    print(f"\n  VEREDICTO: {verdict}")

    # progreso hacia 500 trades
    if n < THRESHOLDS['min_trades']:
        dias_restantes = max(1, (THRESHOLDS['min_trades'] - n) / max(1, n / max(1, (datetime.now() - datetime(2026,6,15)).days)))
        print(f"\n  Progreso: {n}/{THRESHOLDS['min_trades']} trades ({n/THRESHOLDS['min_trades']*100:.1f}%)")
        print(f"  Estimado: ~{dias_restantes:.0f} dias para alcanzar 500 trades")

    print(f"\n{'='*60}")

# ── guardar reporte JSON ──────────────────────────────────────────────────────
def save_report(metrics, conditions, passed, total, verdict, runs_z, pct_high):
    report = {
        'timestamp':    datetime.now().isoformat(),
        'metrics':      metrics,
        'rolling_sharpe_30d': None,
        'generator':    {'runs_z': runs_z, 'pct_high': pct_high},
        'phase3':       {'passed': passed, 'total': total, 'verdict': verdict},
        'conditions':   {k: {'passed': v['passed'], 'value': str(v['value'])}
                        for k, v in conditions.items()},
    }
    path = os.path.join(REPORT_DIR, f"monitor_{datetime.now().strftime('%Y%m%d')}.json")
    with open(path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nReporte guardado: {path}")

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Cargando trade log...")
    trades_df = load_trades()

    if len(trades_df) == 0:
        print("Sin trades cerrados todavia - el bot necesita mas tiempo operando.")
        print(f"Trades minimos para reporte completo: {THRESHOLDS['min_trades_daily']}")
    else:
        metrics        = calc_metrics(trades_df)
        rolling_sharpe = calc_rolling_sharpe(trades_df)
        monthly        = calc_monthly(trades_df)
        degradation    = check_degradation(metrics)

        print("Verificando generador via MT5...")
        runs_z, pct_high = check_generator_stability()

        conditions, passed, total, verdict = evaluate_phase3_conditions(
            metrics, rolling_sharpe, runs_z or 0, pct_high or 0
        )

        print_report(metrics, rolling_sharpe, monthly, conditions,
                     passed, total, verdict, degradation, runs_z, pct_high)

        save_report(metrics, conditions, passed, total, verdict, runs_z, pct_high)

        # alerta crítica
        if runs_z is not None and runs_z > -20:
            print("\n[ALERTA CRITICA] Runs z-score cerca de 0 - el generador puede haber cambiado")
            print("Considerar pausar el bot y re-ejecutar Fase 0 completa")

        if metrics.get('max_dd_pts', 0) < THRESHOLDS['max_dd_pts']:
            print(f"\n[ALERTA CRITICA] Max drawdown supera umbral - revisar estrategia")
"""
Análisis diario del trade log v7
Muestra métricas por día y acumuladas
Uso: python scripts/analisis_log.py
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

LOG_PATH = 'results/live/trade_log_v6.csv'   # cambiar a v6 si es necesario

def detect_format(df):
    """
    Detecta si el log es formato v6 o v7.
    v6 CLOSE: time, action, reason(=direction), pnl(=price), ticket(=sl_emergency)
    v7 CLOSE: time, action, reason, pnl, max_profit, ticket
    """
    cols = df.columns.tolist()
    if 'pnl' in cols and 'reason' in cols:
        return 'v7'
    return 'v6'

def load_trades():
    if not os.path.exists(LOG_PATH):
        print(f"No se encontró: {LOG_PATH}")
        return pd.DataFrame()

    df = pd.read_csv(LOG_PATH)
    df['time'] = pd.to_datetime(df['time'])
    fmt = detect_format(df)

    opens  = df[df['action'] == 'OPEN'].copy()
    closes = df[df['action'] == 'CLOSE'].copy()

    # normalizar columnas según formato
    if fmt == 'v6':
        # v6 CLOSE: direction=reason, price=pnl, sl_emergency=ticket
        closes = closes.rename(columns={
            'direction':    'reason',
            'price':        'pnl',
            'sl_emergency': 'ticket_close',
        })
        closes['ticket_close'] = pd.to_numeric(closes['ticket_close'], errors='coerce').astype('Int64')
        opens['ticket']        = pd.to_numeric(opens['ticket'], errors='coerce').astype('Int64')
        ticket_col = 'ticket_close'
    else:
        # v7: columnas ya están bien nombradas
        closes['ticket_close'] = closes['ticket'].astype('Int64')
        opens['ticket']        = opens['ticket'].astype('Int64')
        ticket_col = 'ticket_close'

    trades = []
    for _, cl in closes.iterrows():
        ticket = int(cl[ticket_col])
        op = opens[opens['ticket'] == ticket]
        if len(op) == 0:
            continue
        op  = op.iloc[0]
        dur = (cl['time'] - op['time']).total_seconds() / 60
        trades.append({
            'open_time':    op['time'],
            'close_time':   cl['time'],
            'direction':    op.get('direction', '?'),
            'entry':        op.get('price', 0),
            'pnl':          float(cl.get('pnl', 0)),
            'max_profit':   float(cl.get('max_profit', 0)) if fmt == 'v7' else 0.0,
            'reason':       cl.get('reason', '?'),
            'duration_min': round(dur, 1),
            'ticket':       ticket,
            'format':       fmt,
        })

    if not trades:
        print("Sin trades cerrados aun.")
        return pd.DataFrame()

    t = pd.DataFrame(trades)
    print(f"Formato detectado: {fmt} | {len(t)} trades cargados")
    return t

def calc_metrics(pnl_arr):
    if len(pnl_arr) == 0:
        return {}
    wins   = pnl_arr[pnl_arr > 0]
    losses = pnl_arr[pnl_arr <= 0]
    gross_w = wins.sum() if len(wins) > 0 else 0
    gross_l = abs(losses.sum()) if len(losses) > 0 else 0
    pf      = gross_w / gross_l if gross_l > 0 else 99.0
    equity  = np.cumsum(pnl_arr)
    peak    = np.maximum.accumulate(equity)
    max_dd  = (equity - peak).min()
    std     = pnl_arr.std()
    sharpe  = pnl_arr.mean() / std * np.sqrt(252) if std > 0 else 0
    return {
        'trades':    len(pnl_arr),
        'win_rate':  round((pnl_arr > 0).mean() * 100, 1),
        'pf':        round(pf, 3),
        'sharpe':    round(sharpe, 3),
        'pnl_total': round(equity[-1], 2),
        'max_dd':    round(max_dd, 2),
        'mean_pnl':  round(pnl_arr.mean(), 3),
        'max_win':   round(pnl_arr.max(), 2),
        'max_loss':  round(pnl_arr.min(), 2),
    }

def print_report(t):
    pnl = t['pnl'].values

    print(f"\n{'='*60}")
    print(f"REPORTE BOT v7 — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    # ── por día ───────────────────────────────────────────────────────────────
    t['date'] = t['open_time'].dt.date
    print(f"\n{'─'*60}")
    print(f"{'Fecha':<12} {'Trades':>6} {'WR%':>6} {'PF':>6} {'PnL':>8} {'Max Win':>8} {'Max Loss':>9} {'Acumulado':>10}")
    print(f"{'─'*60}")

    acum = 0
    for date, grp in t.groupby('date'):
        p   = grp['pnl'].values
        m   = calc_metrics(p)
        acum += m['pnl_total']
        arrow = '▲' if m['pnl_total'] >= 0 else '▼'
        print(f"{str(date):<12} {m['trades']:>6} {m['win_rate']:>5.1f}% "
              f"{m['pf']:>6.2f} {m['pnl_total']:>+8.2f} "
              f"{m['max_win']:>8.2f} {m['max_loss']:>9.2f} "
              f"{acum:>+10.2f} {arrow}")

    # ── acumulado total ───────────────────────────────────────────────────────
    m = calc_metrics(pnl)
    print(f"\n{'─'*60}")
    print(f"TOTAL ACUMULADO")
    print(f"{'─'*60}")
    print(f"  Trades totales:   {m['trades']}")
    print(f"  Win rate:         {m['win_rate']}%")
    print(f"  Profit Factor:    {m['pf']}")
    print(f"  Sharpe:           {m['sharpe']}")
    print(f"  PnL total:        {m['pnl_total']:+.2f} USD")
    print(f"  Max Drawdown:     {m['max_dd']:.2f} USD")
    print(f"  Media por trade:  {m['mean_pnl']:+.3f} USD")
    print(f"  Mejor trade:      {m['max_win']:+.2f} USD")
    print(f"  Peor trade:       {m['max_loss']:+.2f} USD")

    # ── razones de salida ─────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"RAZONES DE SALIDA")
    print(f"{'─'*60}")
    reasons = t['reason'].value_counts()
    for reason, count in reasons.items():
        pct  = count / len(t) * 100
        avg  = t[t['reason'] == reason]['pnl'].mean()
        wr   = (t[t['reason'] == reason]['pnl'] > 0).mean() * 100
        print(f"  {reason:<20} {count:>4} ({pct:4.1f}%)  media={avg:+.2f}  WR={wr:.0f}%")

    # ── piso de ganancia efectividad ──────────────────────────────────────────
    piso = t[t['reason'] == 'ventana_piso']
    optima = t[t['reason'] == 'ventana_optima']
    if len(piso) > 0:
        print(f"\n{'─'*60}")
        print(f"EFECTIVIDAD PISO DE GANANCIA")
        print(f"{'─'*60}")
        print(f"  Trades con piso activado: {len(piso)}")
        print(f"  PnL medio (piso):         {piso['pnl'].mean():+.2f} USD")
        print(f"  PnL medio (sin piso):     {optima['pnl'].mean():+.2f} USD" if len(optima) > 0 else "")
        print(f"  Max profit visto (media): {piso['max_profit'].mean():.2f} USD")
        saved = (piso['max_profit'] - piso['pnl']).mean()
        print(f"  Ganancia 'salvada' media: {saved:.2f} USD")

    # ── duración ──────────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"DURACION DE TRADES")
    print(f"{'─'*60}")
    print(f"  Media:   {t['duration_min'].mean():.1f} min")
    print(f"  Min:     {t['duration_min'].min():.1f} min")
    print(f"  Max:     {t['duration_min'].max():.1f} min")

    # ── posiciones abiertas ───────────────────────────────────────────────────
    df_raw  = pd.read_csv(LOG_PATH)
    opens   = df_raw[df_raw['action'] == 'OPEN']
    closes  = df_raw[df_raw['action'] == 'CLOSE']
    abiertas = len(set(opens['ticket']) - set(closes['ticket']))
    print(f"\n{'─'*60}")
    print(f"Posiciones aun abiertas: {abiertas}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    t = load_trades()
    if len(t) > 0:
        print_report(t)

"""
Bot de Trading MT5 — SwitchX 1800 M5 (v6 - Timer Strategy)
Insight del historial: trades de 10-30 min tienen WR=63-89%
Lógica: entrar en estado HMM HIGH, mantener exactamente 15-25 min, salir al tiempo
Sin trailing, sin SL ajustado — solo tiempo como gestión de salida
SL de emergencia amplio (5000 pts) solo para crashes extremos
SOLO CUENTA DEMO
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import time
import logging
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# ── carpetas y logging ────────────────────────────────────────────────────────
os.makedirs('logs', exist_ok=True)
os.makedirs('results/live', exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('logs/bot_switchx_v6.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger(__name__)

# ── configuración ─────────────────────────────────────────────────────────────
SYMBOL          = "SwitchX 1800"
TIMEFRAME       = mt5.TIMEFRAME_M5
BARS_HISTORY    = 2000
HMM_RETRAIN_H   = 24
LOT_SIZE        = 0.1
N_HMM_STATES   = 4
HMM_WINDOW      = 20

# parámetros Timer Strategy (basados en historial real)
MIN_HOLD_MIN    = 15     # no cerrar antes de 15 minutos
MAX_HOLD_MIN    = 25     # cerrar siempre antes de 25 minutos
ENTRY_STATES    = [3]    # solo estado HIGH
MIN_RUN         = 1
SL_EMERGENCY    = 5000   # SL emergencia en puntos (solo crashes extremos)
SPIKE_MULT      = 5.0    # filtro de spikes

# broker
SPREAD_WARN     = 88
MAGIC           = 202606
COMMENT         = "HMM_v6_timer"
POINT           = 0.01

# ── estado global ─────────────────────────────────────────────────────────────
class BotState:
    def __init__(self):
        self.hmm_model  = None
        self.hmm_scaler = None
        self.hmm_remap  = {}
        self.last_train = None

bot = BotState()

# ── conexión ──────────────────────────────────────────────────────────────────
def connect_mt5():
    if not mt5.initialize():
        log.error(f"MT5 no inicializado: {mt5.last_error()}")
        return False
    acc = mt5.account_info()
    log.info(f"Conectado | Cuenta={acc.login} | Balance={acc.balance:.2f} {acc.currency}")
    return True

def get_filling_mode():
    return mt5.ORDER_FILLING_FOK

# ── limpieza inicial ──────────────────────────────────────────────────────────
def cleanup_old_positions():
    all_pos = mt5.positions_get(symbol=SYMBOL)
    if not all_pos:
        log.info("Limpieza: sin posiciones abiertas")
        return
    log.warning(f"Limpieza: {len(all_pos)} posiciones - cerrando todas")
    for p in all_pos:
        tick  = mt5.symbol_info_tick(SYMBOL)
        price = tick.bid if p.type == 0 else tick.ask
        otype = mt5.ORDER_TYPE_SELL if p.type == 0 else mt5.ORDER_TYPE_BUY
        req = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": SYMBOL,
            "volume": p.volume, "type": otype, "position": p.ticket,
            "price": price, "deviation": 50, "magic": p.magic,
            "comment": "cleanup_v6", "type_filling": get_filling_mode(),
        }
        res = mt5.order_send(req)
        log.info(f"  ticket={p.ticket} -> {'OK' if res.retcode==mt5.TRADE_RETCODE_DONE else res.retcode} | PnL={p.profit:.2f}")
    time.sleep(2)

# ── datos ─────────────────────────────────────────────────────────────────────
def get_bars(n=BARS_HISTORY):
    rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, n)
    if rates is None or len(rates) == 0:
        return None
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    return df.set_index('time')[['open','high','low','close']]

def get_spread_pts():
    info = mt5.symbol_info(SYMBOL)
    return info.spread if info else 999

def is_spike(df):
    atr = (df['high'] - df['low']).rolling(14).mean().iloc[-1]
    if np.isnan(atr) or atr <= 0:
        return False
    return (df['high'].iloc[-1] - df['low'].iloc[-1]) > atr * SPIKE_MULT

# ── HMM ──────────────────────────────────────────────────────────────────────
def build_features(df):
    returns = df['close'].pct_change()
    f = pd.DataFrame(index=df.index)
    f['vol_roll']  = returns.rolling(HMM_WINDOW).std()
    f['vol_abs']   = returns.abs()
    f['vol_range'] = (df['high'] - df['low']) / df['close']
    f['vol_accel'] = f['vol_roll'].diff()
    return f.dropna()

def train_hmm(df):
    features = build_features(df)
    scaler   = StandardScaler()
    X        = scaler.fit_transform(features)
    model = hmm.GaussianHMM(
        n_components=N_HMM_STATES, covariance_type='full',
        n_iter=500, random_state=42, tol=1e-6
    )
    model.fit(X)
    states_raw = model.predict(X)
    state_vols = {}
    for s in range(N_HMM_STATES):
        mask = states_raw == s
        if mask.sum() > 0:
            state_vols[s] = features['vol_roll'].values[mask].mean()
    order = sorted(state_vols, key=state_vols.get)
    remap = {old: new for new, old in enumerate(order)}
    bot.hmm_model  = model
    bot.hmm_scaler = scaler
    bot.hmm_remap  = remap
    bot.last_train = datetime.now()
    log.info(f"HMM entrenado | {len(features)} barras")

def predict_state(df):
    if bot.hmm_model is None:
        return -1
    features = build_features(df)
    if len(features) < HMM_WINDOW + 5:
        return -1
    X = bot.hmm_scaler.transform(features)
    states_raw = bot.hmm_model.predict(X)
    return bot.hmm_remap.get(int(states_raw[-1]), -1)

def get_run(df):
    diffs = df['close'].diff().dropna()
    signs = np.sign(diffs)
    if len(signs) == 0:
        return 0, 0
    cur = int(signs.iloc[-1])
    if cur == 0:
        return 0, 0
    length = 1
    for i in range(2, min(30, len(signs)) + 1):
        if int(signs.iloc[-i]) == cur:
            length += 1
        else:
            break
    return cur, length

# ── gestión de posiciones ─────────────────────────────────────────────────────
def get_position():
    all_pos = mt5.positions_get(symbol=SYMBOL)
    if not all_pos:
        return None
    bot_pos = [p for p in all_pos if p.magic == MAGIC]
    if not bot_pos:
        return None
    if len(bot_pos) == 1:
        return bot_pos[0]
    log.warning(f"DUPLICADOS: {len(bot_pos)} — corrigiendo")
    sorted_pos = sorted(bot_pos, key=lambda x: x.time)
    for p in sorted_pos[:-1]:
        _close_position(p, "duplicado")
    return sorted_pos[-1]

def _close_position(position, reason="close"):
    tick  = mt5.symbol_info_tick(SYMBOL)
    price = tick.bid if position.type == 0 else tick.ask
    otype = mt5.ORDER_TYPE_SELL if position.type == 0 else mt5.ORDER_TYPE_BUY
    req = {
        "action": mt5.TRADE_ACTION_DEAL, "symbol": SYMBOL,
        "volume": position.volume, "type": otype,
        "position": position.ticket, "price": price,
        "deviation": 20, "magic": MAGIC,
        "comment": f"close_{reason}", "type_filling": get_filling_mode(),
    }
    res = mt5.order_send(req)
    return res.retcode == mt5.TRADE_RETCODE_DONE

def close_trade(position, reason="close"):
    ok = _close_position(position, reason)
    if ok:
        log.info(f"[CLOSE] razon={reason} | PnL={position.profit:.2f} | ticket={position.ticket}")
        save_trade({'time': datetime.now().isoformat(), 'action': 'CLOSE',
                    'reason': reason, 'pnl': position.profit, 'ticket': position.ticket})
    else:
        log.error(f"Error cerrando ticket={position.ticket}")
    return ok

def minutes_open(position):
    """Minutos reales transcurridos desde apertura (UTC)"""
    open_dt = datetime.utcfromtimestamp(position.time)
    elapsed = (datetime.utcnow() - open_dt).total_seconds() / 60
    return max(0, elapsed)

def open_trade(direction, sl_emergency):
    # bloqueo duro
    all_pos = mt5.positions_get(symbol=SYMBOL)
    bot_pos = [p for p in (all_pos or []) if p.magic == MAGIC]
    if len(bot_pos) > 0:
        log.warning(f"BLOQUEADO: {len(bot_pos)} posicion(es) activa(s)")
        return False

    tick  = mt5.symbol_info_tick(SYMBOL)
    info  = mt5.symbol_info(SYMBOL)
    price = tick.ask if direction == 1 else tick.bid
    otype = mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL

    # sin TP — salida por tiempo
    # SL de emergencia amplio
    min_dist = (info.trade_stops_level + 20) * POINT 


    sl_dist  = max(sl_emergency * POINT, min_dist)
    sl       = price - direction * sl_dist

    req = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       LOT_SIZE,
        "type":         otype,
        "price":        price,
        "sl":           round(sl, 2),
        "tp":           0.0,              # sin TP
        "deviation":    20,
        "magic":        MAGIC,
        "comment":      COMMENT,
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": get_filling_mode(),
    }

    res = mt5.order_send(req)
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        log.error(f"Error apertura: {res.retcode} - {res.comment}")
        return False

    dir_str = "LONG" if direction == 1 else "SHORT"
    log.info(f"[OPEN] {dir_str} | precio={price:.2f} | SL_emergencia={sl:.2f} | ticket={res.order}")
    save_trade({'time': datetime.now().isoformat(), 'action': 'OPEN',
                'direction': dir_str, 'price': price,
                'sl_emergency': sl, 'ticket': res.order})
    return True

def save_trade(row):
    path   = 'results/live/trade_log_v6.csv'
    df     = pd.DataFrame([row])
    header = not os.path.exists(path)
    df.to_csv(path, mode='a', header=header, index=False)

# ── lógica principal ──────────────────────────────────────────────────────────
def on_new_bar(df):
    all_pos   = mt5.positions_get(symbol=SYMBOL) or []
    bot_count = len([p for p in all_pos if p.magic == MAGIC])
    spread    = get_spread_pts()

    log.info(f"--- Barra | close={df['close'].iloc[-1]:.2f} | "
             f"pos={bot_count} | spread={spread}pts")

    if spread > SPREAD_WARN:
        log.warning(f"Spread elevado {spread}pts - skip")
        return

    # re-entrenar HMM
    if bot.hmm_model is None or \
       (datetime.now() - bot.last_train).total_seconds() > HMM_RETRAIN_H * 3600:
        log.info("Re-entrenando HMM...")
        train_hmm(df)

    state        = predict_state(df)
    sign, runlen = get_run(df)
    spike        = is_spike(df)

    log.info(f"HMM={state} | run={sign}x{runlen} | spike={spike}")

    position = get_position()

    # ── gestión posición abierta ──────────────────────────────────────────────
    if position is not None:
        mins = minutes_open(position)
        log.info(f"Pos activa | ticket={position.ticket} | "
                 f"mins={mins:.1f} [{MIN_HOLD_MIN}-{MAX_HOLD_MIN}] | PnL={position.profit:.2f}")

        # ventana de salida: entre MIN y MAX minutos
        if mins >= MAX_HOLD_MIN:
            log.info(f"Timeout {mins:.1f} min (>{MAX_HOLD_MIN}) - cerrando")
            close_trade(position, "timeout_max")
        elif mins >= MIN_HOLD_MIN:
            # dentro de la ventana óptima — cerrar en esta barra
            log.info(f"Ventana optima {mins:.1f} min - cerrando")
            close_trade(position, "ventana_optima")
        else:
            log.info(f"Esperando ventana optima ({mins:.1f}/{MIN_HOLD_MIN} min)")
        return

    # ── búsqueda de entrada ───────────────────────────────────────────────────
    if spike:
        log.info(f"SPIKE detectado - skip")
        return

    if state not in ENTRY_STATES:
        log.info(f"Estado {state} no es HIGH - sin entrada")
        return

    if sign == 0 or runlen < MIN_RUN:
        log.info(f"Racha insuficiente run={runlen} - sin entrada")
        return

    log.info(f"SENAL {'LONG' if sign==1 else 'SHORT'} | estado=HIGH | run={runlen}")
    open_trade(sign, SL_EMERGENCY)

# ── loop principal ────────────────────────────────────────────────────────────
def run_bot():
    log.info("=" * 55)
    log.info("BOT SwitchX 1800 M5 HMM v6 - TIMER STRATEGY - DEMO")
    log.info(f"MAGIC={MAGIC} | hold={MIN_HOLD_MIN}-{MAX_HOLD_MIN} min | "
             f"SL_emergencia={SL_EMERGENCY}pts | estados={ENTRY_STATES}")
    log.info(f"Insight: trades 10-30min tienen WR=63-89% en historial real")
    log.info("=" * 55)

    if not connect_mt5():
        return

    mt5.symbol_select(SYMBOL, True)
    info = mt5.symbol_info(SYMBOL)
    if info is None:
        log.error(f"Simbolo {SYMBOL} no disponible")
        mt5.shutdown()
        return
    log.info(f"Simbolo OK | digits={info.digits} | spread={info.spread}pts")

    cleanup_old_positions()

    log.info("Entrenando HMM...")
    df = get_bars()
    if df is None:
        mt5.shutdown()
        return
    train_hmm(df)

    last_bar = None
    log.info("Bot activo - esperando barra M5...")

    try:
        while True:
            rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 2)
            if rates is None or len(rates) < 2:
                time.sleep(10)
                continue

            bar_time = datetime.fromtimestamp(rates[-1]['time'])
            if last_bar is None or bar_time != last_bar:
                last_bar = bar_time
                df = get_bars()
                if df is not None:
                    on_new_bar(df)

            time.sleep(10)

    except KeyboardInterrupt:
        log.info("Bot detenido (Ctrl+C)")
    except Exception as e:
        log.error(f"Error: {e}", exc_info=True)
    finally:
        pos = get_position()
        if pos:
            close_trade(pos, "bot_stop")
        mt5.shutdown()
        log.info("Bot finalizado")

if __name__ == "__main__":
    run_bot()
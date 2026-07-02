"""
Bot de Trading MT5 — SwitchX 1800 M5 (v4 - sin SL fijo)
Cambio principal: elimina SL fijo que era golpeado por spikes
Salidas: timeout (20 barras) + state exit (HMM sale de HIGH)
SL de emergencia: 1000 puntos (proteccion ante crash extremo)
SOLO CUENTA DEMO
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from datetime import datetime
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
        logging.FileHandler('logs/bot_switchx_v4.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger(__name__)

# ── configuración ─────────────────────────────────────────────────────────────
SYMBOL         = "SwitchX 1800"
TIMEFRAME      = mt5.TIMEFRAME_M5
BARS_HISTORY   = 2000
HMM_RETRAIN_H  = 24
LOT_SIZE       = 0.1
N_HMM_STATES  = 4
HMM_WINDOW     = 20

# parámetros v4
TP_MULT           = 3.0     # TP = 3 x ATR
SL_EMERGENCY_PTS  = 10000    # SL de emergencia en puntos (solo para crashes)
ENTRY_STATES      = [3]     # solo estado HIGH
MAX_BARS          = 20      # timeout: 20 barras M5 = 100 minutos
MIN_RUN           = 1
USE_STATE_EXIT    = True    # cerrar cuando HMM sale de estado HIGH

# broker
SPREAD_WARN    = 88
MAGIC          = 202604        # v4 magic nuevo
COMMENT        = "HMM_v4"
POINT          = 0.01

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
    return mt5.ORDER_FILLING_FOK  # confirmado Weltrade

# ── limpieza inicial ──────────────────────────────────────────────────────────
def cleanup_old_positions():
    all_pos = mt5.positions_get(symbol=SYMBOL)
    if not all_pos:
        log.info("Limpieza: sin posiciones abiertas")
        return
    log.warning(f"Limpieza inicial: {len(all_pos)} posiciones - cerrando todas")
    for p in all_pos:
        tick  = mt5.symbol_info_tick(SYMBOL)
        price = tick.bid if p.type == 0 else tick.ask
        otype = mt5.ORDER_TYPE_SELL if p.type == 0 else mt5.ORDER_TYPE_BUY
        req = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": SYMBOL,
            "volume": p.volume, "type": otype, "position": p.ticket,
            "price": price, "deviation": 50, "magic": p.magic,
            "comment": "cleanup_v4", "type_filling": get_filling_mode(),
        }
        res = mt5.order_send(req)
        if res.retcode == mt5.TRADE_RETCODE_DONE:
            log.info(f"  Cerrado ticket={p.ticket} | PnL={p.profit:.2f}")
        else:
            log.error(f"  Error cerrando ticket={p.ticket}: {res.retcode}")
    time.sleep(2)
    remaining = mt5.positions_get(symbol=SYMBOL)
    log.info(f"Limpieza completa | restantes: {len(remaining) if remaining else 0}")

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

def get_atr(df, period=14):
    return (df['high'] - df['low']).rolling(period).mean()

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
    # duplicados — cerrar los más antiguos
    log.warning(f"DUPLICADOS: {len(bot_pos)} posiciones - corrigiendo")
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
        log.info(f"[CLOSE] razon={reason} | PnL={position.profit:.2f} USD | ticket={position.ticket}")
        save_trade({'time': datetime.now().isoformat(), 'action': 'CLOSE',
                    'reason': reason, 'pnl': position.profit, 'ticket': position.ticket})
    else:
        log.error(f"Error cerrando ticket={position.ticket}")
    return ok

def count_bars_open(position):
    open_dt = datetime.utcfromtimestamp(position.time)
    now_utc = datetime.utcnow()
    elapsed = (now_utc - open_dt).total_seconds()
    return max(0, int(elapsed / 300))

def open_trade(direction, tp_price, sl_emergency):
    tick  = mt5.symbol_info_tick(SYMBOL)
    price = tick.ask if direction == 1 else tick.bid
    otype = mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL

    req = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       LOT_SIZE,
        "type":         otype,
        "price":        price,
        "sl":           round(sl_emergency, 2),   # solo emergencia
        "tp":           round(tp_price, 2),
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
    log.info(f"[OPEN] {dir_str} | precio={price:.2f} | "
             f"TP={tp_price:.2f} | SL_emergencia={sl_emergency:.2f} | ticket={res.order}")
    save_trade({'time': datetime.now().isoformat(), 'action': 'OPEN',
                'direction': dir_str, 'price': price,
                'tp': tp_price, 'sl_emergency': sl_emergency, 'ticket': res.order})
    return True

def save_trade(row):
    path   = 'results/live/trade_log_v4.csv'
    df     = pd.DataFrame([row])
    header = not os.path.exists(path)
    df.to_csv(path, mode='a', header=header, index=False)

# ── lógica principal ──────────────────────────────────────────────────────────
def on_new_bar(df):
    all_pos   = mt5.positions_get(symbol=SYMBOL) or []
    bot_count = len([p for p in all_pos if p.magic == MAGIC])
    spread    = get_spread_pts()

    log.info(f"--- Nueva barra | close={df['close'].iloc[-1]:.2f} | "
             f"pos_bot={bot_count} | spread={spread}pts")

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
    atr          = get_atr(df).iloc[-1]

    log.info(f"HMM={state} | run={sign}x{runlen} | ATR={atr:.4f}")

    position = get_position()

    # ── gestión posición abierta ──────────────────────────────────────────────
    if position is not None:
        bars      = count_bars_open(position)
        timeout   = bars >= MAX_BARS
        state_exit = USE_STATE_EXIT and state not in ENTRY_STATES

        log.info(f"Posicion activa | ticket={position.ticket} | "
                 f"bars={bars}/{MAX_BARS} | HMM={state} | PnL={position.profit:.2f}")

        if timeout:
            log.info(f"Timeout {bars} barras - cerrando")
            close_trade(position, reason="timeout")
        elif state_exit:
            log.info(f"State exit: HMM={state} salio de HIGH - cerrando")
            close_trade(position, reason="state_exit")

        return  # siempre retornar si hay posicion

    # ── búsqueda de entrada ───────────────────────────────────────────────────
    log.info("Sin posicion - evaluando entrada")

    if state not in ENTRY_STATES:
        log.info(f"Estado {state} no es HIGH - sin entrada")
        return

    if sign == 0 or runlen < MIN_RUN:
        log.info(f"Racha insuficiente run={runlen} - sin entrada")
        return

    if np.isnan(atr) or atr <= 0:
        log.warning("ATR invalido - skip")
        return

    tick  = mt5.symbol_info_tick(SYMBOL)
    entry = tick.ask if sign == 1 else tick.bid

    # TP basado en ATR
    tp_dist      = max(atr * TP_MULT, 132 * POINT * 2)
    tp_price     = entry + sign * tp_dist

    # SL de emergencia: 1000 puntos (solo ante spike extremo)
    sl_emergency = entry - sign * SL_EMERGENCY_PTS * POINT

    log.info(f"SENAL {'LONG' if sign==1 else 'SHORT'} | "
             f"ATR={atr:.4f} | TP_dist={tp_dist:.4f} | "
             f"TP={tp_price:.2f} | SL_emergencia={sl_emergency:.2f}")

    open_trade(sign, tp_price, sl_emergency)

# ── loop principal ────────────────────────────────────────────────────────────
def run_bot():
    log.info("=" * 55)
    log.info("BOT SwitchX 1800 M5 HMM v4 - DEMO")
    log.info(f"MAGIC={MAGIC} | sin SL fijo | TP={TP_MULT}xATR | "
             f"SL_emergencia={SL_EMERGENCY_PTS}pts | max_bars={MAX_BARS} | "
             f"state_exit={USE_STATE_EXIT}")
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

    log.info("Cargando datos y entrenando HMM...")
    df = get_bars()
    if df is None:
        log.error("Sin datos")
        mt5.shutdown()
        return
    train_hmm(df)

    last_bar = None
    log.info("Bot activo - esperando nueva barra M5...")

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
        log.info("Bot detenido por usuario (Ctrl+C)")
    except Exception as e:
        log.error(f"Error inesperado: {e}", exc_info=True)
    finally:
        pos = get_position()
        if pos:
            log.info("Cerrando posicion antes de salir...")
            close_trade(pos, reason="bot_stop")
        mt5.shutdown()
        log.info("Bot finalizado")

if __name__ == "__main__":
    run_bot()
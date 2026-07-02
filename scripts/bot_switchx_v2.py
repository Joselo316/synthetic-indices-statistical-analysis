"""
Bot de Trading MT5 — SwitchX 1800 M5 (v2 - corregido)
Fixes: doble posición, ATR scale, encoding Windows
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

# ── encoding Windows ──────────────────────────────────────────────────────────
os.makedirs('logs', exist_ok=True)
os.makedirs('results/live', exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('logs/bot_switchx.log', encoding='utf-8'),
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

# parámetros validados
SL_MULT         = 1.0
TP_MULT         = 3.0
ENTRY_STATES    = [3]
MAX_BARS        = 3
MIN_RUN         = 1

# broker
SPREAD_WARN_PTS = 88
MAGIC           = 202601
COMMENT         = "HMM_SwitchX_v2"
POINT           = 0.01   # 2 dígitos

# ── estado global ─────────────────────────────────────────────────────────────
class BotState:
    def __init__(self):
        self.hmm_model    = None
        self.hmm_scaler   = None
        self.hmm_remap    = {}
        self.last_train   = None

bot = BotState()

# ── MT5 ──────────────────────────────────────────────────────────────────────
def connect_mt5():
    if not mt5.initialize():
        log.error(f"MT5 no inicializado: {mt5.last_error()}")
        return False
    acc = mt5.account_info()
    log.info(f"Conectado | Cuenta: {acc.login} | Balance: {acc.balance:.2f} {acc.currency}")
    return True

def get_filling_mode():
    return mt5.ORDER_FILLING_FOK   # confirmado para Weltrade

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

def get_atr_price(df, period=14):
    """ATR en precio (misma unidad que el precio del instrumento)"""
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
    """Retorna (signo, longitud) de la racha actual"""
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

# ── posiciones ────────────────────────────────────────────────────────────────
def get_position():
    """Verifica posición activa directamente en MT5"""
    positions = mt5.positions_get(symbol=SYMBOL)
    if not positions:
        return None
    bot_positions = [p for p in positions if p.magic == MAGIC]
    if not bot_positions:
        return None
    # si hay más de una (bug anterior), cerrar todas menos la más reciente
    if len(bot_positions) > 1:
        log.warning(f"ALERTA: {len(bot_positions)} posiciones abiertas - cerrando exceso")
        for p in sorted(bot_positions, key=lambda x: x.time)[:-1]:
            close_trade(p, reason="duplicado")
        return bot_positions[-1]
    return bot_positions[0]
MAX_BARS = 10   # dar más tiempo para alcanzar el TP

def count_bars_open(position):
    open_dt = datetime.fromtimestamp(position.time)
    elapsed = (datetime.now() - open_dt).total_seconds()
    return int(elapsed / (5 * 60))

def open_trade(direction, sl_price, tp_price):
    tick  = mt5.symbol_info_tick(SYMBOL)
    price = tick.ask if direction == 1 else tick.bid
    otype = mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL

    req = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       LOT_SIZE,
        "type":         otype,
        "price":        price,
        "sl":           round(sl_price, 2),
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
    log.info(f"[OPEN] {dir_str} | precio={price:.2f} | SL={sl_price:.2f} | TP={tp_price:.2f} | ticket={res.order}")
    save_trade({'time': datetime.now().isoformat(), 'action': 'OPEN',
                'direction': dir_str, 'price': price,
                'sl': sl_price, 'tp': tp_price, 'ticket': res.order})
    return True

def close_trade(position, reason):
    tick  = mt5.symbol_info_tick(SYMBOL)
    price = tick.bid if position.type == 0 else tick.ask
    otype = mt5.ORDER_TYPE_SELL if position.type == 0 else mt5.ORDER_TYPE_BUY

    req = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       position.volume,
        "type":         otype,
        "position":     position.ticket,
        "price":        price,
        "deviation":    20,
        "magic":        MAGIC,
        "comment":      f"close_{reason}",
        "type_filling": get_filling_mode(),
    }

    res = mt5.order_send(req)
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        log.error(f"Error cierre: {res.retcode} - {res.comment}")
        return False

    log.info(f"[CLOSE] razon={reason} | PnL={position.profit:.2f} USD | ticket={position.ticket}")
    save_trade({'time': datetime.now().isoformat(), 'action': 'CLOSE',
                'reason': reason, 'pnl': position.profit, 'ticket': position.ticket})
    return True

def save_trade(row):
    path = 'results/live/trade_log.csv'
    df   = pd.DataFrame([row])
    header = not os.path.exists(path)
    df.to_csv(path, mode='a', header=header, index=False)

# ── lógica principal ──────────────────────────────────────────────────────────
def on_new_bar(df):
    # verificación de integridad
    all_bot_pos = [p for p in (mt5.positions_get(symbol=SYMBOL) or []) if p.magic == MAGIC]
    log.info(f"Posiciones bot en MT5: {len(all_bot_pos)}")
    if len(all_bot_pos) > 1:
        log.warning("Multiples posiciones detectadas - corrigiendo")
    spread = get_spread_pts()
    if spread > SPREAD_WARN_PTS:
        log.warning(f"Spread elevado {spread}pts - skip")
        return

    # re-entrenar HMM si es necesario
    if bot.hmm_model is None or \
       (datetime.now() - bot.last_train).total_seconds() > HMM_RETRAIN_H * 3600:
        log.info("Re-entrenando HMM...")
        train_hmm(df)

    state       = predict_state(df)
    sign, runlen = get_run(df)
    atr         = get_atr_price(df).iloc[-1]
    close       = df['close'].iloc[-1]

    log.info(f"Barra | close={close:.2f} | HMM={state} | run={sign}x{runlen} | "
             f"spread={spread}pts | ATR={atr:.4f}")

    position = get_position()

    # ── gestión posición abierta ──────────────────────────────────────────────
    if position is not None:
        bars = count_bars_open(position)
        log.info(f"Posicion abierta | ticket={position.ticket} | bars={bars} | PnL={position.profit:.2f}")
        if bars >= MAX_BARS:
            log.info(f"Timeout {bars} barras - cerrando")
            close_trade(position, reason="timeout")
        return   # ← CRÍTICO: si hay posición abierta, NO buscar nueva entrada

    # ── búsqueda de entrada ───────────────────────────────────────────────────
    if state not in ENTRY_STATES:
        log.info(f"Estado {state} no es HIGH - sin entrada")
        return

    if sign == 0 or runlen < MIN_RUN:
        log.info(f"Racha insuficiente ({runlen}) - sin entrada")
        return

    if np.isnan(atr) or atr <= 0:
        log.warning("ATR invalido - skip")
        return

    # SL y TP en precio (ATR ya está en precio)
    sl_dist = max(atr * SL_MULT, 132 * POINT)
    tp_dist = max(atr * TP_MULT, 132 * POINT * 2)

    tick = mt5.symbol_info_tick(SYMBOL)
    entry = tick.ask if sign == 1 else tick.bid
    sl    = entry - sign * sl_dist
    tp    = entry + sign * tp_dist

    log.info(f"SENAL {'LONG' if sign==1 else 'SHORT'} | ATR={atr:.4f} | "
             f"SL_dist={sl_dist:.4f} | TP_dist={tp_dist:.4f} | "
             f"SL={sl:.2f} | TP={tp:.2f}")

    open_trade(sign, sl, tp)

# ── loop principal ────────────────────────────────────────────────────────────
def run_bot():
    log.info("=" * 50)
    log.info("BOT SwitchX 1800 M5 HMM v2 - DEMO")
    log.info(f"SL={SL_MULT}xATR | TP={TP_MULT}xATR | estados={ENTRY_STATES} | max_bars={MAX_BARS}")
    log.info("=" * 50)

    if not connect_mt5():
        return

    mt5.symbol_select(SYMBOL, True)
    info = mt5.symbol_info(SYMBOL)
    if info is None:
        log.error(f"Simbolo {SYMBOL} no disponible")
        mt5.shutdown()
        return

    log.info(f"Simbolo OK | digits={info.digits} | spread={info.spread}pts")

    df = get_bars()
    if df is None:
        mt5.shutdown()
        return
    train_hmm(df)

    last_bar = None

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
        log.info("Bot detenido por usuario")
    except Exception as e:
        log.error(f"Error inesperado: {e}", exc_info=True)
    finally:
        pos = get_position()
        if pos:
            close_trade(pos, reason="bot_stop")
        mt5.shutdown()
        log.info("Bot finalizado")

if __name__ == "__main__":
    run_bot()
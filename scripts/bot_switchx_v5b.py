"""
Bot de Trading MT5 — SwitchX 1800 M5 (v5b - trailing desde inicio)
Trailing activo desde la primera actualización — sin umbral de activación
SL siempre 200 pts detrás del precio máximo favorable alcanzado
Pérdida máxima = TRAIL_DIST_PTS desde el mejor precio tocado
SOLO CUENTA DEMO
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import time
import threading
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
        logging.FileHandler('logs/bot_switchx_v5b.log', encoding='utf-8'),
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
N_HMM_STATES    = 4
HMM_WINDOW      = 20

# parámetros de entrada
TP_MULT         = 3.0     # TP = 2 x ATR
SL_INITIAL_PTS  = 200    # SL inicial (primera barra, antes del primer tick)
ENTRY_STATES    = [3]
MAX_BARS        = 20
MIN_RUN         = 1
USE_STATE_EXIT  = True
SPIKE_MULT      = 5.0

# trailing stop — activo desde el primer tick
TRAIL_DIST_PTS   = 150    # SL queda 200 pts detrás del mejor precio
TRAIL_UPDATE_SEC = 1      # actualizar cada 5 segundos

# broker
SPREAD_WARN     = 88
MAGIC           = 202605
COMMENT         = "HMM_v5b"
POINT           = 0.01

# ── estado global ─────────────────────────────────────────────────────────────
class BotState:
    def __init__(self):
        self.hmm_model    = None
        self.hmm_scaler   = None
        self.hmm_remap    = {}
        self.last_train   = None
        self.stop_trailing = False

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
            "comment": "cleanup_v5b", "type_filling": get_filling_mode(),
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

def get_atr(df, period=14):
    return (df['high'] - df['low']).rolling(period).mean()

def is_spike(df, multiplier=SPIKE_MULT):
    atr = get_atr(df).iloc[-1]
    if np.isnan(atr) or atr <= 0:
        return False
    last_range = df['high'].iloc[-1] - df['low'].iloc[-1]
    return last_range > atr * multiplier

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

def modify_sl(ticket, new_sl, current_tp):
    req = {
        "action":   mt5.TRADE_ACTION_SLTP,
        "symbol":   SYMBOL,
        "position": ticket,
        "sl":       round(new_sl, 2),
        "tp":       round(current_tp, 2),
    }
    res = mt5.order_send(req)
    return res.retcode == mt5.TRADE_RETCODE_DONE

def count_bars_open(position):
    open_dt = datetime.utcfromtimestamp(position.time)
    elapsed = (datetime.utcnow() - open_dt).total_seconds()
    return max(0, int(elapsed / 300))

# ── trailing stop dinámico ────────────────────────────────────────────────────
def trailing_stop_thread():
    """
    Activo desde el primer tick — sin umbral de activación.
    Mantiene el SL siempre TRAIL_DIST_PTS detrás del mejor precio alcanzado.

    Para LONG:
      mejor_precio = max(precio actual, mejor precio histórico)
      nuevo_SL = mejor_precio - TRAIL_DIST_PTS * POINT
      SL solo sube, nunca baja

    Para SHORT:
      mejor_precio = min(precio actual, mejor precio histórico)
      nuevo_SL = mejor_precio + TRAIL_DIST_PTS * POINT
      SL solo baja, nunca sube
    """
    log.info(f"[TRAIL] Iniciado | dist={TRAIL_DIST_PTS}pts | update={TRAIL_UPDATE_SEC}s")

    best_price   = None   # mejor precio favorable alcanzado
    current_sl   = None   # SL actual en MT5
    trail_dist   = TRAIL_DIST_PTS * POINT

    while not bot.stop_trailing:
        try:
            position = get_position()

            if position is None:
                # posición cerrada — reset y salir del thread
                log.info("[TRAIL] Posicion cerrada — thread terminado")
                break

            tick      = mt5.symbol_info_tick(SYMBOL)
            direction = 1 if position.type == 0 else -1
            # precio de mercado en la dirección de la posición
            market_price = tick.bid if direction == 1 else tick.ask
            entry        = position.price_open
            profit_pts   = direction * (market_price - entry) / POINT

            # actualizar mejor precio alcanzado
            if best_price is None:
                best_price = market_price
            else:
                if direction == 1:
                    best_price = max(best_price, market_price)
                else:
                    best_price = min(best_price, market_price)

            # calcular nuevo SL basado en mejor precio
            new_sl = best_price - direction * trail_dist

            # SL solo se mueve a favor (nunca retrocede)
            sl_mejora = current_sl is None or \
                        (direction == 1  and new_sl > current_sl) or \
                        (direction == -1 and new_sl < current_sl)

            if sl_mejora:
                ok = modify_sl(position.ticket, new_sl, position.tp)
                if ok:
                    prev_sl    = current_sl
                    current_sl = new_sl
                    prev_str = f"{prev_sl:.2f}" if prev_sl is not None else "ini"
                    log.info(f"[TRAIL] SL: {prev_str} -> "
                             f"{new_sl:.2f} | mejor={best_price:.2f} | "
                             f"profit={profit_pts:.0f}pts")
                else:
                    log.debug(f"[TRAIL] modify_sl rechazado (precio moviendose rapido)")
            else:
                log.debug(f"[TRAIL] SL mantiene {current_sl:.2f} | "
                          f"precio={market_price:.2f} | mejor={best_price:.2f} | "
                          f"profit={profit_pts:.0f}pts")

        except Exception as e:
            log.error(f"[TRAIL] Error: {e}")

        time.sleep(TRAIL_UPDATE_SEC)

    log.info("[TRAIL] Thread finalizado")

# ── apertura de trades ────────────────────────────────────────────────────────
def open_trade(direction, tp_price, sl_initial):
    # bloqueo duro — verificar directamente en MT5
    all_pos = mt5.positions_get(symbol=SYMBOL)
    bot_pos = [p for p in (all_pos or []) if p.magic == MAGIC]
    if len(bot_pos) > 0:
        log.warning(f"BLOQUEADO: {len(bot_pos)} posicion(es) activa(s)")
        return False

    tick  = mt5.symbol_info_tick(SYMBOL)
    price = tick.ask if direction == 1 else tick.bid
    otype = mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL

    req = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       LOT_SIZE,
        "type":         otype,
        "price":        price,
        "sl":           round(sl_initial, 2),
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
             f"TP={tp_price:.2f} | SL_ini={sl_initial:.2f} | ticket={res.order}")
    save_trade({'time': datetime.now().isoformat(), 'action': 'OPEN',
                'direction': dir_str, 'price': price,
                'tp': tp_price, 'sl_initial': sl_initial, 'ticket': res.order})
    return True

def save_trade(row):
    path   = 'results/live/trade_log_v5b.csv'
    df     = pd.DataFrame([row])
    header = not os.path.exists(path)
    df.to_csv(path, mode='a', header=header, index=False)

# ── lógica principal por barra ────────────────────────────────────────────────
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
    atr          = get_atr(df).iloc[-1]
    spike        = is_spike(df)

    log.info(f"HMM={state} | run={sign}x{runlen} | ATR={atr:.4f} | spike={spike}")

    position = get_position()

    # ── gestión posición abierta ──────────────────────────────────────────────
    if position is not None:
        bars       = count_bars_open(position)
        timeout    = bars >= MAX_BARS
        state_exit = USE_STATE_EXIT and state not in ENTRY_STATES

        log.info(f"Pos activa | ticket={position.ticket} | "
                 f"bars={bars}/{MAX_BARS} | PnL={position.profit:.2f}")

        if timeout:
            log.info(f"Timeout {bars} barras - cerrando")
            bot.stop_trailing = True
            time.sleep(1)
            close_trade(position, "timeout")
        elif state_exit:
            log.info(f"State exit HMM={state} - cerrando")
            bot.stop_trailing = True
            time.sleep(1)
            close_trade(position, "state_exit")
        return

    # ── búsqueda de entrada ───────────────────────────────────────────────────
    if spike:
        log.info(f"SPIKE detectado (>{SPIKE_MULT}xATR) - skip")
        return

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

    tp_dist  = max(atr * TP_MULT, 132 * POINT * 2)
    tp_price = entry + sign * tp_dist
    sl_init  = entry - sign * SL_INITIAL_PTS * POINT

    log.info(f"SENAL {'LONG' if sign==1 else 'SHORT'} | "
             f"ATR={atr:.4f} | TP={tp_price:.2f} | SL_ini={sl_init:.2f}")

    if open_trade(sign, tp_price, sl_init):
        # lanzar trailing desde el primer tick
        bot.stop_trailing = False
        trail = threading.Thread(target=trailing_stop_thread, daemon=True)
        trail.start()

# ── loop principal ────────────────────────────────────────────────────────────
def run_bot():
    log.info("=" * 55)
    log.info("BOT SwitchX 1800 M5 HMM v5b - DEMO")
    log.info(f"MAGIC={MAGIC} | TP={TP_MULT}xATR | SL_ini={SL_INITIAL_PTS}pts")
    log.info(f"Trailing desde inicio | dist={TRAIL_DIST_PTS}pts | update={TRAIL_UPDATE_SEC}s")
    log.info(f"Spike filter={SPIKE_MULT}xATR | state_exit={USE_STATE_EXIT}")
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
        bot.stop_trailing = True
        time.sleep(1)
        pos = get_position()
        if pos:
            close_trade(pos, "bot_stop")
        mt5.shutdown()
        log.info("Bot finalizado")

if __name__ == "__main__":
    run_bot()
"""
Bot de Trading MT5 — SwitchX 1800 M5 (v5 - trailing stop dinamico)
Trailing stop intravela: se mueve cada 5 segundos siguiendo el precio
Activa cuando ganancia > TRAIL_START_PTS, mantiene TRAIL_DIST_PTS de distancia
Protege contra spikes sin cortar posiciones en movimientos normales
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
        logging.FileHandler('logs/bot_switchx_v5.log', encoding='utf-8'),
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

# parámetros de entrada
TP_MULT         = 2.0     # TP = 2 x ATR
SL_INITIAL_PTS  = 3000    # SL inicial amplio (emergencia) en puntos
ENTRY_STATES    = [3]     # solo estado HIGH
MAX_BARS        = 20      # timeout en barras M5
MIN_RUN         = 1
USE_STATE_EXIT  = True    # cerrar cuando HMM sale de HIGH

# trailing stop dinámico (intravela)
TRAIL_START_PTS  = 400    # activar trailing cuando ganancia >= 50 puntos
TRAIL_DIST_PTS   = 200    # SL queda 30 puntos detrás del precio actual
TRAIL_UPDATE_SEC = 5     # actualizar trailing cada 5 segundos
SPIKE_MULT       = 5.0   # si rango vela > 5xATR = spike, skip entrada

# broker
SPREAD_WARN     = 88
MAGIC           = 202605
COMMENT         = "HMM_v5"
POINT           = 0.01

# ── estado global ─────────────────────────────────────────────────────────────
class BotState:
    def __init__(self):
        self.hmm_model    = None
        self.hmm_scaler   = None
        self.hmm_remap    = {}
        self.last_train   = None
        self.trailing_active = False  # trailing thread activo
        self.trail_sl        = None   # SL actual del trailing
        self.stop_trailing   = False  # señal para detener thread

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
            "comment": "cleanup_v5", "type_filling": get_filling_mode(),
        }
        res = mt5.order_send(req)
        status = "OK" if res.retcode == mt5.TRADE_RETCODE_DONE else f"ERROR {res.retcode}"
        log.info(f"  ticket={p.ticket} → {status} | PnL={p.profit:.2f}")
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
    """Detecta si la última vela fue un spike anormal"""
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
    # duplicados — cerrar todos menos el más reciente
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

def modify_sl(position, new_sl):
    """Modifica el SL de una posición abierta"""
    req = {
        "action":   mt5.TRADE_ACTION_SLTP,
        "symbol":   SYMBOL,
        "position": position.ticket,
        "sl":       round(new_sl, 2),
        "tp":       position.tp,
    }
    res = mt5.order_send(req)
    return res.retcode == mt5.TRADE_RETCODE_DONE

def count_bars_open(position):
    open_dt = datetime.utcfromtimestamp(position.time)
    elapsed = (datetime.utcnow() - open_dt).total_seconds()
    return max(0, int(elapsed / 300))

# ── trailing stop dinámico (hilo separado) ────────────────────────────────────
def trailing_stop_thread():
    """
    Corre en paralelo al loop principal.
    Cada TRAIL_UPDATE_SEC segundos:
    1. Obtiene precio actual
    2. Calcula ganancia flotante
    3. Si ganancia >= TRAIL_START_PTS → activa/mueve el trailing SL
    4. El SL solo se mueve a favor, nunca en contra
    """
    log.info(f"[TRAIL] Thread iniciado | start={TRAIL_START_PTS}pts | dist={TRAIL_DIST_PTS}pts")
    trail_sl_current = None
    trail_activated  = False

    while not bot.stop_trailing:
        try:
            position = get_position()

            if position is None:
                # sin posición — resetear trailing
                if trail_activated:
                    log.info("[TRAIL] Posicion cerrada — trailing reseteado")
                    trail_activated  = False
                    trail_sl_current = None
                time.sleep(TRAIL_UPDATE_SEC)
                continue

            tick      = mt5.symbol_info_tick(SYMBOL)
            direction = 1 if position.type == 0 else -1
            current   = tick.bid if direction == 1 else tick.ask
            entry     = position.price_open
            profit_pts = direction * (current - entry) / POINT

            # calcular nuevo SL trailing
            trail_dist_price = TRAIL_DIST_PTS * POINT
            new_sl = current - direction * trail_dist_price

            if not trail_activated:
                if profit_pts >= TRAIL_START_PTS:
                    # activar trailing por primera vez
                    trail_activated  = True
                    trail_sl_current = new_sl
                    ok = modify_sl(position, trail_sl_current)
                    log.info(f"[TRAIL] ACTIVADO | profit={profit_pts:.0f}pts | "
                             f"SL movido a {trail_sl_current:.2f} | ok={ok}")
                else:
                    log.debug(f"[TRAIL] Esperando | profit={profit_pts:.0f}pts "
                              f"(necesita {TRAIL_START_PTS}pts)")
            else:
                # trailing ya activo — mover SL solo si mejora
                sl_mejora = (direction == 1  and new_sl > trail_sl_current) or \
                            (direction == -1 and new_sl < trail_sl_current)

                if sl_mejora:
                    trail_sl_current = new_sl
                    ok = modify_sl(position, trail_sl_current)
                    log.info(f"[TRAIL] SL movido a {trail_sl_current:.2f} | "
                             f"profit={profit_pts:.0f}pts | ok={ok}")
                else:
                    log.debug(f"[TRAIL] SL mantiene {trail_sl_current:.2f} | "
                              f"profit={profit_pts:.0f}pts")

        except Exception as e:
            log.error(f"[TRAIL] Error: {e}")

        time.sleep(TRAIL_UPDATE_SEC)

    log.info("[TRAIL] Thread detenido")

# ── apertura de trades ────────────────────────────────────────────────────────
def open_trade(direction, tp_price, sl_initial):
    # verificacion dura — NUNCA abrir si ya hay posicion
    all_pos = mt5.positions_get(symbol=SYMBOL)
    bot_pos = [p for p in (all_pos or []) if p.magic == MAGIC]
    if len(bot_pos) > 0:
        log.warning(f"BLOQUEADO: {len(bot_pos)} posicion(es) activa(s) — no se abre nueva")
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
    path   = 'results/live/trade_log_v5.csv'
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
            close_trade(position, "timeout")
        elif state_exit:
            log.info(f"State exit HMM={state} - cerrando")
            bot.stop_trailing = True
            close_trade(position, "state_exit")
        return

    # ── búsqueda de entrada ───────────────────────────────────────────────────
    if spike:
        log.info(f"SPIKE detectado (rango > {SPIKE_MULT}xATR) - skip entrada")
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
    sl_init  = entry - sign * SL_INITIAL_PTS * POINT  # SL amplio inicial

    log.info(f"SENAL {'LONG' if sign==1 else 'SHORT'} | "
             f"ATR={atr:.4f} | TP={tp_price:.2f} | SL_ini={sl_init:.2f}")

    if open_trade(sign, tp_price, sl_init):
        # iniciar trailing stop en hilo separado
        bot.stop_trailing = False
        trail_thread = threading.Thread(target=trailing_stop_thread, daemon=True)
        trail_thread.start()

# ── loop principal ────────────────────────────────────────────────────────────
def run_bot():
    log.info("=" * 55)
    log.info("BOT SwitchX 1800 M5 HMM v5 - DEMO")
    log.info(f"MAGIC={MAGIC} | TP={TP_MULT}xATR | SL_ini={SL_INITIAL_PTS}pts")
    log.info(f"Trailing: start={TRAIL_START_PTS}pts | dist={TRAIL_DIST_PTS}pts | "
             f"update={TRAIL_UPDATE_SEC}s")
    log.info(f"Spike filter: {SPIKE_MULT}xATR | state_exit={USE_STATE_EXIT}")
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
        pos = get_position()
        if pos:
            close_trade(pos, "bot_stop")
        mt5.shutdown()
        log.info("Bot finalizado")

if __name__ == "__main__":
    run_bot()
"""
Bot de Trading MT5 — SwitchX 1800 M5
Estrategia: HMM estado HIGH + seguimiento de racha
Parámetros validados: SL=1.0×ATR, TP=3.0×ATR, estado=[3], max_bars=3, min_run=1
Sharpe walk-forward: 4.3–5.3 | PF: 1.73–1.94 | Max DD: -12,969 pts

SOLO USAR EN CUENTA DEMO HASTA VALIDACIÓN COMPLETA
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import time
import logging
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs('logs', exist_ok=True)
os.makedirs('results/live', exist_ok=True)

# ── configuración ─────────────────────────────────────────────────────────────
SYMBOL          = "SwitchX 1800"
TIMEFRAME       = mt5.TIMEFRAME_M5
BARS_HISTORY    = 2000          # barras para entrenar HMM
HMM_RETRAIN_H   = 24           # re-entrenar HMM cada 24 horas
LOT_SIZE        = 0.1           # lote mínimo para demo
N_HMM_STATES   = 4
HMM_WINDOW      = 20            # ventana features

# parámetros validados
SL_MULT         = 1.0
TP_MULT         = 3.0
ENTRY_STATES    = [3]           # solo estado HIGH
MAX_BARS        = 3
MIN_RUN         = 1

# broker
SPREAD_WARN_PTS = 88            # advertir si spread > 2x normal
MAGIC           = 202601        # ID único del bot
COMMENT         = "HMM_SwitchX"

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('logs/bot_switchx.log'),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)



# ── estado global del bot ─────────────────────────────────────────────────────
class BotState:
    def __init__(self):
        self.hmm_model      = None
        self.hmm_scaler     = None
        self.last_train_dt  = None
        self.current_state  = -1
        self.run_length     = 0
        self.last_sign      = 0
        self.last_bar_time  = None
        self.trade_log      = []

bot = BotState()

# ── conexión MT5 ──────────────────────────────────────────────────────────────
def connect_mt5():
    if not mt5.initialize():
        log.error(f"MT5 no inicializado: {mt5.last_error()}")
        return False
    account = mt5.account_info()
    if account is None:
        log.error("No se pudo obtener info de cuenta")
        return False
    log.info(f"Conectado | Cuenta: {account.login} | Balance: {account.balance:.2f} {account.currency}")
    return True

def disconnect_mt5():
    mt5.shutdown()
    log.info("MT5 desconectado")

# ── datos de mercado ──────────────────────────────────────────────────────────
def get_bars(n_bars=BARS_HISTORY):
    rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, n_bars)
    if rates is None or len(rates) == 0:
        log.error(f"Sin datos para {SYMBOL}")
        return None
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df = df.set_index('time')[['open','high','low','close']]
    return df

def get_spread_pts():
    info = mt5.symbol_info(SYMBOL)
    return info.spread if info else 999

def get_atr(df, period=14):
    atr = (df['high'] - df['low']).rolling(period).mean()
    return atr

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
        n_components=N_HMM_STATES,
        covariance_type='full',
        n_iter=500,
        random_state=42,
        tol=1e-6
    )
    model.fit(X)

    # ordenar estados por volatilidad (0=LOW, 3=HIGH)
    states_raw = model.predict(X)
    state_vols = {}
    for s in range(N_HMM_STATES):
        mask = states_raw == s
        if mask.sum() > 0:
            state_vols[s] = features['vol_roll'].values[mask].mean()
    order = sorted(state_vols, key=state_vols.get)
    remap = {old: new for new, old in enumerate(order)}

    bot.hmm_model   = model
    bot.hmm_scaler  = scaler
    bot.hmm_remap   = remap
    bot.last_train_dt = datetime.now()
    log.info(f"HMM entrenado | {len(features)} barras | estados ordenados por volatilidad")
    return True

def predict_current_state(df):
    if bot.hmm_model is None:
        return -1
    features = build_features(df)
    if len(features) < HMM_WINDOW + 5:
        return -1
    X = bot.hmm_scaler.transform(features)
    states_raw = bot.hmm_model.predict(X)
    current_raw = int(states_raw[-1])
    return bot.hmm_remap.get(current_raw, -1)

# ── gestión de rachas ─────────────────────────────────────────────────────────
def update_run(df):
    """Calcula la racha actual basada en las últimas barras."""
    returns = df['close'].diff()
    signs   = np.sign(returns.dropna())
    if len(signs) < 2:
        return 0, 0

    current_sign = int(signs.iloc[-1])
    run_len = 1
    for i in range(2, min(20, len(signs)) + 1):
        if int(signs.iloc[-i]) == current_sign:
            run_len += 1
        else:
            break

    return current_sign, run_len

# ── gestión de posiciones ─────────────────────────────────────────────────────
def get_open_position():
    positions = mt5.positions_get(symbol=SYMBOL)
    if positions is None or len(positions) == 0:
        return None
    for p in positions:
        if p.magic == MAGIC:
            return p
    return None

def count_bars_since_open(position):
    if position is None:
        return 0
    open_time  = datetime.fromtimestamp(position.time)
    rates      = mt5.copy_rates_from(SYMBOL, TIMEFRAME, open_time, MAX_BARS + 5)
    return len(rates) if rates is not None else 0

def get_filling_mode():
    return mt5.ORDER_FILLING_FOK

def open_trade(direction, entry_price, sl_price, tp_price):
    order_type = mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL
    price      = mt5.symbol_info_tick(SYMBOL).ask if direction == 1 else mt5.symbol_info_tick(SYMBOL).bid
    filling    = get_filling_mode()

    request = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       LOT_SIZE,
        "type":         order_type,
        "price":        price,
        "sl":           sl_price,
        "tp":           tp_price,
        "deviation":    20,
        "magic":        MAGIC,
        "comment":      COMMENT,
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": filling,
    }

    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        log.error(f"Error al abrir orden: {result.retcode} — {result.comment}")
        return False

    direction_str = "LONG" if direction == 1 else "SHORT"
    log.info(f"✓ TRADE ABIERTO | {direction_str} | entrada={price:.2f} | SL={sl_price:.2f} | TP={tp_price:.2f} | ticket={result.order}")
    bot.trade_log.append({
        'time':      datetime.now().isoformat(),
        'action':    'OPEN',
        'direction': direction_str,
        'price':     price,
        'sl':        sl_price,
        'tp':        tp_price,
        'ticket':    result.order,
    })
    return True

def close_trade(position, reason="manual"):
    direction  = position.type   # 0=buy, 1=sell
    order_type = mt5.ORDER_TYPE_SELL if direction == 0 else mt5.ORDER_TYPE_BUY
    price      = mt5.symbol_info_tick(SYMBOL).bid if direction == 0 else mt5.symbol_info_tick(SYMBOL).ask
    filling    = get_filling_mode()

    request = {
        "action":    mt5.TRADE_ACTION_DEAL,
        "symbol":    SYMBOL,
        "volume":    position.volume,
        "type":      order_type,
        "position":  position.ticket,
        "price":     price,
        "deviation": 20,
        "magic":     MAGIC,
        "comment":   f"close_{reason}",
        "type_filling": filling,
    }

    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        log.error(f"Error al cerrar orden: {result.retcode} — {result.comment}")
        return False

    pnl = position.profit
    log.info(f"✓ TRADE CERRADO | razón={reason} | PnL={pnl:.2f} USD | ticket={position.ticket}")
    bot.trade_log.append({
        'time':   datetime.now().isoformat(),
        'action': 'CLOSE',
        'reason': reason,
        'pnl':    pnl,
        'ticket': position.ticket,
    })
    return True

# ── lógica principal por barra ────────────────────────────────────────────────
def on_new_bar(df):
    spread_pts = get_spread_pts()
    if spread_pts > SPREAD_WARN_PTS:
        log.warning(f"Spread elevado: {spread_pts} pts (>{SPREAD_WARN_PTS}) — skip")
        return

    # re-entrenar HMM si es necesario
    needs_retrain = (
        bot.hmm_model is None or
        bot.last_train_dt is None or
        (datetime.now() - bot.last_train_dt).total_seconds() > HMM_RETRAIN_H * 3600
    )
    if needs_retrain:
        log.info("Re-entrenando HMM...")
        train_hmm(df)

    # estado HMM actual
    current_state = predict_current_state(df)
    current_sign, run_len = update_run(df)
    atr_current = get_atr(df).iloc[-1]

    log.info(f"Barra nueva | close={df['close'].iloc[-1]:.2f} | "
             f"HMM_state={current_state} | run={current_sign}×{run_len} | "
             f"spread={spread_pts}pts | ATR={atr_current:.2f}")

    position = get_open_position()

    # ── gestión de posición abierta ───────────────────────────────────────────
    if position is not None:
        bars_open = count_bars_since_open(position)
        if bars_open >= MAX_BARS:
            log.info(f"Timeout ({bars_open} barras) — cerrando")
            close_trade(position, reason="timeout")
        return

    # ── búsqueda de entrada ───────────────────────────────────────────────────
    if current_state not in ENTRY_STATES:
        log.debug(f"Estado {current_state} no en ENTRY_STATES {ENTRY_STATES} — sin entrada")
        return

    if run_len < MIN_RUN or current_sign == 0:
        log.debug(f"Racha insuficiente ({run_len} barras) — sin entrada")
        return

    # calcular SL y TP
    if np.isnan(atr_current) or atr_current == 0:
        log.warning("ATR inválido — skip")
        return

    sl_dist = max(atr_current * SL_MULT, 132 * 0.01)
    tp_dist = max(atr_current * TP_MULT, 132 * 0.01 * 1.5)

    tick        = mt5.symbol_info_tick(SYMBOL)
    entry_price = tick.ask if current_sign == 1 else tick.bid
    sl_price    = entry_price - current_sign * sl_dist
    tp_price    = entry_price + current_sign * tp_dist

    log.info(f"SEÑAL | dir={'LONG' if current_sign==1 else 'SHORT'} | "
             f"estado=HIGH | run={run_len} | SL={sl_price:.2f} | TP={tp_price:.2f}")

    open_trade(current_sign, entry_price, sl_price, tp_price)

# ── loop principal ────────────────────────────────────────────────────────────
def run_bot():
    log.info("="*50)
    log.info("BOT INICIADO — SwitchX 1800 M5 HMM")
    log.info(f"Params: SL={SL_MULT}×ATR | TP={TP_MULT}×ATR | estados={ENTRY_STATES} | max_bars={MAX_BARS}")
    log.info("MODO DEMO — solo cuenta de práctica")
    log.info("="*50)

    if not connect_mt5():
        return

    # verificar símbolo
    mt5.symbol_select(SYMBOL, True)
    symbol_info = mt5.symbol_info(SYMBOL)
    if symbol_info is None:
        log.error(f"Símbolo {SYMBOL} no disponible")
        disconnect_mt5()
        return

    log.info(f"Símbolo: {SYMBOL} | Dígitos: {symbol_info.digits} | Spread: {symbol_info.spread}pts")

    # entrenamiento inicial
    log.info("Cargando datos iniciales y entrenando HMM...")
    df = get_bars(BARS_HISTORY)
    if df is None:
        disconnect_mt5()
        return
    train_hmm(df)

    last_bar_time = None

    try:
        while True:
            # detectar nueva barra M5
            rates = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, 2)
            if rates is None or len(rates) < 2:
                time.sleep(10)
                continue

            current_bar_time = datetime.fromtimestamp(rates[-1]['time'])

            if last_bar_time is None or current_bar_time != last_bar_time:
                last_bar_time = current_bar_time

                # actualizar datos
                df = get_bars(BARS_HISTORY)
                if df is not None:
                    on_new_bar(df)

                # guardar log de trades
                if bot.trade_log:
                    pd.DataFrame(bot.trade_log).to_csv(
                        'results/live/trade_log.csv', index=False)

            # esperar próxima barra (revisar cada 10 segundos)
            time.sleep(10)

    except KeyboardInterrupt:
        log.info("Bot detenido por usuario (Ctrl+C)")
    except Exception as e:
        log.error(f"Error inesperado: {e}", exc_info=True)
    finally:
        # cerrar posiciones abiertas al detener
        position = get_open_position()
        if position is not None:
            log.info("Cerrando posición abierta antes de salir...")
            close_trade(position, reason="bot_stop")
        disconnect_mt5()
        log.info("Bot finalizado")

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_bot()
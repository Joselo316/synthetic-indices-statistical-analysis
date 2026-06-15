"""
Test de apertura y cierre de operación en MT5
Abre un trade de prueba, espera 10 segundos y lo cierra
"""

import MetaTrader5 as mt5
import time
from datetime import datetime

SYMBOL   = "SwitchX 1800"
LOT_SIZE = 0.1
MAGIC    = 999999

def get_filling_mode():
    info = mt5.symbol_info(SYMBOL)
    if info is None:
        return mt5.ORDER_FILLING_RETURN
    filling = info.filling_mode
    if filling & mt5.ORDER_FILLING_RETURN:
        return mt5.ORDER_FILLING_RETURN
    elif filling & mt5.ORDER_FILLING_FOK:
        return mt5.ORDER_FILLING_FOK
    elif filling & mt5.ORDER_FILLING_IOC:
        return mt5.ORDER_FILLING_IOC
    return mt5.ORDER_FILLING_RETURN

def test_trade():
    # conectar
    if not mt5.initialize():
        print(f"ERROR: MT5 no inicializado — {mt5.last_error()}")
        return

    account = mt5.account_info()
    print(f"Cuenta: {account.login} | Balance: {account.balance:.2f} USD")

    mt5.symbol_select(SYMBOL, True)
    info   = mt5.symbol_info(SYMBOL)
    tick   = mt5.symbol_info_tick(SYMBOL)
    filling = get_filling_mode()

    print(f"Símbolo: {SYMBOL} | Ask={tick.ask:.2f} | Bid={tick.bid:.2f} | Spread={info.spread}pts")
    print(f"Filling mode detectado: {filling}")

    # calcular SL y TP mínimos (150 puntos = 1.50 precio)
    sl_dist = 150 * 0.01
    tp_dist = 300 * 0.01
    price   = tick.ask
    sl      = round(price - sl_dist, 2)
    tp      = round(price + tp_dist, 2)

    print(f"\nAbriendo BUY de prueba | precio={price:.2f} | SL={sl:.2f} | TP={tp:.2f}")

    request = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       LOT_SIZE,
        "type":         mt5.ORDER_TYPE_BUY,
        "price":        price,
        "sl":           sl,
        "tp":           tp,
        "deviation":    20,
        "magic":        MAGIC,
        "comment":      "test_open",
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": filling,
    }

    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"ERROR apertura: {result.retcode} — {result.comment}")
        mt5.shutdown()
        return

    ticket = result.order
    print(f"✓ TRADE ABIERTO | ticket={ticket}")

    # esperar 10 segundos
    print("\nEsperando 10 segundos antes de cerrar...")
    for i in range(10, 0, -1):
        print(f"  {i}...", end=' ', flush=True)
        time.sleep(1)
    print()

    # obtener posición
    positions = mt5.positions_get(symbol=SYMBOL)
    position  = None
    for p in (positions or []):
        if p.magic == MAGIC:
            position = p
            break

    if position is None:
        print("Posición no encontrada (puede haber tocado SL/TP)")
        mt5.shutdown()
        return

    tick  = mt5.symbol_info_tick(SYMBOL)
    price_close = tick.bid

    print(f"Cerrando | precio_cierre={price_close:.2f} | PnL_actual={position.profit:.2f} USD")

    close_request = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       position.volume,
        "type":         mt5.ORDER_TYPE_SELL,
        "position":     position.ticket,
        "price":        price_close,
        "deviation":    20,
        "magic":        MAGIC,
        "comment":      "test_close",
        "type_filling": filling,
    }

    result_close = mt5.order_send(close_request)
    if result_close.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"ERROR cierre: {result_close.retcode} — {result_close.comment}")
    else:
        print(f"✓ TRADE CERRADO | PnL final={position.profit:.2f} USD")
        print(f"\nTest completado exitosamente — el bot puede abrir y cerrar operaciones.")

    mt5.shutdown()

if __name__ == "__main__":
    test_trade()
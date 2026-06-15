"""
Detecta el filling mode correcto para Weltrade
"""
import MetaTrader5 as mt5

SYMBOL   = "SwitchX 1800"
LOT_SIZE = 0.1

mt5.initialize()
mt5.symbol_select(SYMBOL, True)

info  = mt5.symbol_info(SYMBOL)
tick  = mt5.symbol_info_tick(SYMBOL)

print(f"symbol filling_mode raw value: {info.filling_mode}")
print(f"SYMBOL_FILLING_FOK    = {mt5.ORDER_FILLING_FOK}")
print(f"SYMBOL_FILLING_IOC    = {mt5.ORDER_FILLING_IOC}")
print(f"SYMBOL_FILLING_RETURN = {mt5.ORDER_FILLING_RETURN}")
print(f"ORDER_FILLING_FOK     = {mt5.ORDER_FILLING_FOK}")
print(f"ORDER_FILLING_IOC     = {mt5.ORDER_FILLING_IOC}")
print(f"ORDER_FILLING_RETURN  = {mt5.ORDER_FILLING_RETURN}")
print()

price  = tick.ask
sl     = round(price - 2.00, 2)
tp     = round(price + 4.00, 2)

for mode_name, mode_val in [
    ("ORDER_FILLING_FOK",    mt5.ORDER_FILLING_FOK),
    ("ORDER_FILLING_IOC",    mt5.ORDER_FILLING_IOC),
    ("ORDER_FILLING_RETURN", mt5.ORDER_FILLING_RETURN),
]:
    request = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       SYMBOL,
        "volume":       LOT_SIZE,
        "type":         mt5.ORDER_TYPE_BUY,
        "price":        price,
        "sl":           sl,
        "tp":           tp,
        "deviation":    20,
        "magic":        888888,
        "comment":      f"test_{mode_name}",
        "type_time":    mt5.ORDER_TIME_GTC,
        "type_filling": mode_val,
    }
    result = mt5.order_send(request)
    if result.retcode == mt5.TRADE_RETCODE_DONE:
        print(f"✓ FUNCIONA: {mode_name} (valor={mode_val}) | ticket={result.order}")
        # cerrar inmediatamente
        pos = mt5.positions_get(ticket=result.order)
        if pos:
            mt5.order_send({
                "action":       mt5.TRADE_ACTION_DEAL,
                "symbol":       SYMBOL,
                "volume":       LOT_SIZE,
                "type":         mt5.ORDER_TYPE_SELL,
                "position":     result.order,
                "price":        mt5.symbol_info_tick(SYMBOL).bid,
                "deviation":    20,
                "magic":        888888,
                "comment":      "test_close",
                "type_filling": mode_val,
            })
            print(f"  → Cerrado correctamente")
        break
    else:
        print(f"✗ FALLA: {mode_name} (valor={mode_val}) | error={result.retcode} {result.comment}")

mt5.shutdown()
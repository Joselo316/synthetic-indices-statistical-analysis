import MetaTrader5 as mt5

mt5.initialize()

symbols = ["TrendX 1800", "SwitchX 1800", "TrendX 1200", "SwitchX 1200"]

print(f"{'Símbolo':<20} {'Spread (pts)':>12} {'Ask':>10} {'Bid':>10} {'Diff precio':>12}")
print("-" * 70)

for symbol in symbols:
    mt5.symbol_select(symbol, True)
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if info and tick:
        diff = tick.ask - tick.bid
        print(f"{symbol:<20} {info.spread:>12} {tick.ask:>10.2f} {tick.bid:>10.2f} {diff:>12.4f}")
    else:
        print(f"{symbol:<20} No disponible")

mt5.shutdown()
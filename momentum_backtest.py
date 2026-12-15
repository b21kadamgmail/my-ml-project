"""Run a long-only momentum backtest on the downloaded Yahoo Finance CSVs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LOOKBACK = 20
HOLD = 5
TOP = 3
STARTING_CASH = 100_000
COST_BPS_PER_SIDE = 10  # Illustrative combined fees and slippage.


def run_backtest(data_dir):
    stocks = pd.read_csv(data_dir / "yahoo_nse_daily_prices.csv", parse_dates=["date"])
    index = pd.read_csv(data_dir / "yahoo_nifty50_daily.csv", parse_dates=["date"])
    benchmark = index.set_index('date').sort_index()
    if not benchmark.index.is_unique:
        raise ValueError('Duplicate dates in the benchmark CSV.')
    dates = benchmark.index

    if len(dates) < LOOKBACK + HOLD + 1:
        raise ValueError("Need at least 26 benchmark sessions for one complete batch.")
    if stocks.empty or not stocks["date"].isin(dates).all():
        raise ValueError("Stock CSV is empty or contains dates outside the benchmark calendar.")

    opens = stocks.pivot(index="date", columns="symbol", values="open").reindex(dates)
    closes = stocks.pivot(index="date", columns="symbol", values="close").reindex(dates)
    if len(closes.columns) < TOP:
        raise ValueError(f"Need at least {TOP} stock symbols.")

    for name, prices in [
        ("stock opens", opens),
        ("stock closes", closes),
        ("benchmark prices", benchmark[["open", "close"]]),
    ]:
        if not (np.isfinite(prices) & (prices > 0)).all().all():
            raise ValueError(f"Missing or invalid {name}. Check the input CSVs.")

    momentum = closes / closes.shift(LOOKBACK) - 1
    cost_rate = COST_BPS_PER_SIDE / 10_000
    cash = STARTING_CASH
    trades = []

    # The exit day's close can also generate the next signal.
    for i in range(LOOKBACK, len(dates) - HOLD, HOLD):
        signal, entry, exit_date = dates[i], dates[i + 1], dates[i + HOLD]
        picks = momentum.loc[signal].sort_index().nlargest(TOP)
        budget = cash / TOP
        benchmark_return = benchmark.at[exit_date, "close"] / benchmark.at[entry, "open"] - 1
        batch_cash = 0.0

        for rank, (symbol, score) in enumerate(picks.items(), start=1):
            entry_price = opens.at[entry, symbol]
            exit_price = closes.at[exit_date, symbol]
            units = budget / (entry_price * (1 + cost_rate))
            proceeds = units * exit_price * (1 - cost_rate)
            net_return = proceeds / budget - 1
            batch_cash += proceeds
            trades.append({
                "signal_date": signal,
                "entry_date": entry,
                "exit_date": exit_date,
                "rank": rank,
                "symbol": symbol,
                "momentum_pct": score * 100,
                "entry_open": entry_price,
                "exit_close": exit_price,
                "allocation_inr": budget,
                "model_units": units,
                "cost_inr": units * (entry_price + exit_price) * cost_rate,
                "net_pnl_inr": proceeds - budget,
                "net_return_pct": net_return * 100,
                "nifty_return_pct": benchmark_return * 100,
                "excess_return_pp": (net_return - benchmark_return) * 100,
            })

        cash = batch_cash

    return pd.DataFrame(trades), cash


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("momentum_trade_log.csv"))
    args = parser.parse_args()

    log, ending_cash = run_backtest(args.data_dir)
    log.to_csv(args.output, index=False, date_format="%Y-%m-%d", float_format="%.8f")
    print(f"Batches: {log['signal_date'].nunique()} | Trades: {len(log)}")
    print(f"Ending cash: INR {ending_cash:,.2f}")
    print(f"Net backtest return: {ending_cash / STARTING_CASH - 1:+.2%}")
    print(f"Saved {args.output.resolve()}")


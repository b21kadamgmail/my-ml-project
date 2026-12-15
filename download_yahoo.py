from pathlib import Path

import pandas as pd
import yfinance as yf

symbols = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "SBIN"]
project = Path(__file__).resolve().parent


def fetch(ticker, columns):
    print(f"Downloading {ticker}...", flush=True)
    bars = yf.Ticker(ticker).history(
        start="2022-01-01",
        end="2026-01-01",  # Exclusive, so February 28 is included
        interval="1d",
        auto_adjust=True,
        timeout=30,
        raise_errors=True,
    )
    if bars.empty:
        raise SystemExit(f"No daily data returned for {ticker}.")

    result = bars[columns].copy()
    result.columns = [column.lower() for column in columns]
    result.insert(0, "date", bars.index.strftime("%Y-%m-%d"))
    return result


stocks = []
for symbol in symbols:
    prices = fetch(f"{symbol}.NS", ["Open", "High", "Low", "Close", "Volume"])
    prices.insert(1, "symbol", symbol)
    stocks.append(prices)
    print(f"{symbol}: {len(prices)} sessions")

nifty = fetch("^NSEI", ["Open", "Close"])
print(f"Nifty 50: {len(nifty)} sessions")

pd.concat(stocks, ignore_index=True).sort_values(["date", "symbol"]).to_csv(
    project / "yahoo_nse_daily_prices.csv", index=False
)
nifty.to_csv(project / "yahoo_nifty50_daily.csv", index=False)
print("Saved both CSVs.")
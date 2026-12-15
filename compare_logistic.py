"""Compare walk-forward logistic regression with the 20-session momentum rule."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from momentum_backtest import COST_BPS_PER_SIDE, HOLD, LOOKBACK, STARTING_CASH, TOP

FEATURES = ["return_5", "return_20", "volatility_20", "volume_ratio_20"]


def load_prices(folder):
    stocks = pd.read_csv(folder / "yahoo_nse_daily_prices.csv", parse_dates=["date"])
    benchmark = pd.read_csv(folder / "yahoo_nifty50_daily.csv", parse_dates=["date"])
    benchmark = benchmark.set_index("date").sort_index()[["open", "close"]]
    dates = benchmark.index
    if dates.empty or dates.hasnans or not dates.is_unique:
        raise ValueError("The benchmark needs valid, unique session dates.")
    if stocks.empty or stocks["symbol"].isna().any() or not stocks["date"].isin(dates).all():
        raise ValueError("Check stock symbols and dates against the benchmark.")

    panels = {
        column: stocks.pivot(index="date", columns="symbol", values=column)
        .sort_index(axis=1)
        .reindex(dates)
        for column in ("open", "close", "volume")
    }
    if len(panels["open"].columns) < TOP:
        raise ValueError(f"At least {TOP} stock symbols are required.")
    for name, frame in {**panels, "benchmark": benchmark}.items():
        if not np.isfinite(frame).all().all():
            raise ValueError(f"Missing or non-finite values in {name}. Check session coverage.")
        if not (frame >= 0 if name == "volume" else frame > 0).all().all():
            raise ValueError(f"Expected positive values in {name}. Check the CSV.")
    zero_volume = panels["volume"].eq(0)
    if zero_volume.any().any():
        affected = dates[zero_volume.any(axis=1)]
        print(f"Masking zero-volume stock bars on {', '.join(affected.strftime('%Y-%m-%d'))}.")
        for name in panels:
            panels[name] = panels[name].mask(zero_volume)
    return panels, benchmark


def build_examples(panels, benchmark):
    opens, closes, volume = (panels[key] for key in ("open", "close", "volume"))
    stock_return = closes.shift(-HOLD) / opens.shift(-1) - 1
    index_return = benchmark["close"].shift(-HOLD) / benchmark["open"].shift(-1) - 1
    excess = stock_return.sub(index_return, axis=0)

    features = {
        "return_5": closes / closes.shift(5) - 1,
        "return_20": closes / closes.shift(LOOKBACK) - 1,
        "volatility_20": closes.pct_change().rolling(LOOKBACK).std(),
        "volume_ratio_20": volume / volume.rolling(LOOKBACK).mean(),
        "excess": excess,
    }
    samples = pd.concat({key: frame.stack() for key, frame in features.items()}, axis=1)
    samples.index.names = ["date", "symbol"]
    dates = benchmark.index
    exit_by_signal = pd.Series(dates, index=dates).shift(-HOLD)
    samples["label_exit"] = samples.index.get_level_values("date").map(exit_by_signal)
    return samples.dropna(subset=FEATURES), index_return


def fill_batch(strategy, ranked, signal, entry, exit_date, cash, panels, index_return):
    budget = cash / TOP
    cost_rate = COST_BPS_PER_SIDE / 10_000
    rows = []

    for rank, (symbol, score) in enumerate(ranked.items(), start=1):
        entry_price = panels["open"].at[entry, symbol]
        exit_price = panels["close"].at[exit_date, symbol]
        if pd.isna(entry_price) or pd.isna(exit_price):
            raise ValueError(f"{strategy}: {symbol} has no usable fill on {entry.date()} or {exit_date.date()}.")
        units = budget / (entry_price * (1 + cost_rate))
        proceeds = units * exit_price * (1 - cost_rate)
        net_return = proceeds / budget - 1
        rows.append({
            "strategy": strategy,
            "signal_date": signal,
            "entry_date": entry,
            "exit_date": exit_date,
            "rank": rank,
            "symbol": symbol,
            "ranking_score": score,
            "entry_open": entry_price,
            "exit_close": exit_price,
            "allocation_inr": budget,
            "model_units": units,
            "cost_inr": units * (entry_price + exit_price) * cost_rate,
            "net_pnl_inr": proceeds - budget,
            "net_return_pct": net_return * 100,
            "nifty_return_pct": index_return * 100,
            "excess_return_pp": (net_return - index_return) * 100,
        })

    return rows, cash + sum(row["net_pnl_inr"] for row in rows)


def compare(data_dir, test_start, min_train_sessions):
    panels, benchmark = load_prices(data_dir)
    dates = benchmark.index
    samples, index_returns = build_examples(panels, benchmark)
    feature_counts = samples.groupby(level="date").size()
    first = max(LOOKBACK, dates.searchsorted(test_start))
    if first + HOLD >= len(dates):
        raise ValueError("The test period needs a signal and five later trading sessions.")

    cash = {"momentum": STARTING_CASH, "logistic": STARTING_CASH}
    trades, equity, scores = [], [], []

    for i in range(first, len(dates) - HOLD, HOLD):
        signal, entry, exit_date = dates[i], dates[i + 1], dates[i + HOLD]
        # Orders enter tomorrow. Labels ending at today's close are already known.
        train = samples.loc[samples["label_exit"].le(signal)].dropna(subset=["excess"])
        train_dates = train.index.get_level_values("date").nunique()
        if train_dates < min_train_sessions:
            raise ValueError(
                f"{signal.date()}: only {train_dates} completed training signal dates. "
                "Download earlier history or choose a later test start."
            )

        y = train["excess"].gt(0).astype(int)
        if y.nunique() != 2:
            raise ValueError(f"{signal.date()}: training data needs both outcome classes.")
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[FEATURES], y)

        if feature_counts.get(signal, 0) < TOP:
            print(f"{signal.date()}: both strategies sit out due to incomplete features.")
            continue
        today = samples.xs(signal).sort_index()
        probability = pd.Series(model.predict_proba(today[FEATURES])[:, 1], index=today.index)
        for symbol, score in probability.items():
            scores.append({
                "signal_date": signal,
                "exit_date": exit_date,
                "symbol": symbol,
                "model_probability": score,
                "outperformed_before_costs": int(today.at[symbol, "excess"] > 0) if pd.notna(today.at[symbol, "excess"]) else None,
                "training_signal_dates": train_dates,
                "latest_training_exit": train["label_exit"].max(),
            })

        rankings = {"momentum": today["return_20"], "logistic": probability}
        for strategy, ranking in rankings.items():
            rows, cash[strategy] = fill_batch(
                strategy, ranking.nlargest(TOP), signal, entry, exit_date,
                cash[strategy], panels, index_returns.at[signal],
            )
            trades.extend(rows)
            equity.append({"strategy": strategy, "date": exit_date, "cash_inr": cash[strategy]})

    if not trades:
        raise ValueError("No complete test batches with sufficient feature coverage.")
    log = pd.DataFrame(trades)
    balances = pd.DataFrame(equity)
    metrics = []
    for strategy, rows in log.groupby("strategy"):
        path = pd.concat([
            pd.Series([STARTING_CASH]),
            balances.loc[balances["strategy"].eq(strategy), "cash_inr"],
        ], ignore_index=True)
        metrics.append({
            "strategy": strategy,
            "batches": rows["signal_date"].nunique(),
            "trades": len(rows),
            "ending_cash_inr": path.iloc[-1],
            "net_return_pct": (path.iloc[-1] / STARTING_CASH - 1) * 100,
            "batch_close_max_drawdown_pct": (1 - path / path.cummax()).max() * 100,
            "beat_nifty_after_costs_pct": rows["excess_return_pp"].gt(0).mean() * 100,
        })
    return log, pd.DataFrame(metrics), balances, pd.DataFrame(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("model_comparison"))
    parser.add_argument("--test-start", required=True, type=pd.Timestamp)
    parser.add_argument("--min-train-sessions", type=int, default=252)
    args = parser.parse_args()
    if args.min_train_sessions < 1:
        parser.error("--min-train-sessions must be positive")

    log, metrics, balances, scores = compare(args.data_dir, args.test_start, args.min_train_sessions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, frame in [
        ("trade_log.csv", log), ("comparison.csv", metrics),
        ("batch_equity.csv", balances), ("model_scores.csv", scores),
    ]:
        frame.to_csv(args.output_dir / filename, index=False, date_format="%Y-%m-%d", float_format="%.8f")
    print(metrics.round(2).to_string(index=False))
    print(f"Saved results to {args.output_dir.resolve()}")


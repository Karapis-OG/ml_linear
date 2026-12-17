"""Basic linear regression on daily stock data pulled from Alpaca.

Predicts the NEXT day's return from a few simple features built from past data.
Reads ALPACA_API_KEY and ALPACA_API_SECRET from the environment.
Run directly (python linear_regression.py) to print backtest results.
"""
import os
from datetime import datetime

import numpy as np
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

TICKER = "ASND"                 # change to the ticker you want to trade
START = datetime(2023, 1, 1)    # how far back to pull history
FEATURES = ["ret_1d", "ret_5d", "ma_ratio", "vol_chg", "volatility"]


def load_data() -> pd.DataFrame:
    """Return a DataFrame with columns: date, close, volume (one row per day)."""
    client = StockHistoricalDataClient(
        os.environ["ALPACA_API_KEY"], os.environ["ALPACA_API_SECRET"]
    )
    req = StockBarsRequest(
        symbol_or_symbols=TICKER,
        timeframe=TimeFrame.Day,
        start=START,
        feed="iex",   # free accounts can't use the full SIP feed on recent data
    )
    df = client.get_stock_bars(req).df.reset_index()
    df["date"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None).dt.normalize()
    return df[["date", "close", "volume"]]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").reset_index(drop=True).copy()
    df["ret_1d"] = df["close"].pct_change()
    df["ret_5d"] = df["close"].pct_change(5)
    df["ma_ratio"] = df["close"] / df["close"].rolling(20).mean() - 1
    df["vol_chg"] = df["volume"].pct_change()
    df["volatility"] = df["ret_1d"].rolling(10).std()
    # Target: tomorrow's return (shift -1 so each row predicts the next day)
    df["target"] = df["ret_1d"].shift(-1)
    return df.replace([np.inf, -np.inf], np.nan).dropna()


def fit_ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Xb = np.column_stack([np.ones(len(X)), X])  # add intercept
    coef, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return coef


def predict(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X]) @ coef


def main():
    df = build_features(load_data())

    # Time-ordered split (never shuffle time series): first 80% train, last 20% test
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]

    # Standardize using training stats only, to avoid leaking test data
    mu, sd = train[FEATURES].mean(), train[FEATURES].std()
    X_train = ((train[FEATURES] - mu) / sd).to_numpy()
    X_test = ((test[FEATURES] - mu) / sd).to_numpy()
    y_train, y_test = train["target"].to_numpy(), test["target"].to_numpy()

    coef = fit_ols(X_train, y_train)
    pred = predict(coef, X_test)

    ss_res = np.sum((y_test - pred) ** 2)
    ss_tot = np.sum((y_test - y_test.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    rmse = np.sqrt(np.mean((y_test - pred) ** 2))
    direction = np.mean(np.sign(pred) == np.sign(y_test))

    print(f"Rows: train={len(train)}, test={len(test)}")
    print("Coefficients (standardized features):")
    print(f"  intercept: {coef[0]: .6f}")
    for name, c in zip(FEATURES, coef[1:]):
        print(f"  {name:<11}: {c: .6f}")
    print(f"Test R^2: {r2:.4f}   RMSE: {rmse:.5f}   Direction accuracy: {direction:.1%}")


if __name__ == "__main__":
    main()
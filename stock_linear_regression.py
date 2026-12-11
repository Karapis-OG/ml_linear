"""Basic linear regression on stock data.

Predicts the NEXT day's return from a few simple features built from past data.
Only edit load_data() so it returns your data; everything else is ready to run.
"""
import numpy as np
import pandas as pd


import sqlite3

from pathlib import Path
DB_PATH = Path(__file__).resolve().parent / "local_stocks.sqlite"
TICKER = "ASND"          # change to any ticker in your database
TABLE = None             # None = auto-detect the first table with 7 columns


def load_data() -> pd.DataFrame:
    """Load intraday bars from SQLite and roll them up to one row per trading day.

    Assumes column order: ticker, timestamp, open, high, low, close, volume.
    """
    with sqlite3.connect(DB_PATH) as conn:
        table = TABLE
        if table is None:
            for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"):
                if len(conn.execute(f'PRAGMA table_info("{name}")').fetchall()) == 7:
                    table = name
                    break
        if table is None:
            raise RuntimeError("No 7-column table found; set TABLE manually")
        raw = pd.read_sql_query(f'SELECT * FROM "{table}"', conn)

    raw.columns = ["ticker", "timestamp", "open", "high", "low", "close", "volume"]
    raw = raw[raw["ticker"] == TICKER].copy()
    if raw.empty:
        raise RuntimeError(f"No rows for ticker {TICKER!r}")

    # Timestamps are UTC; convert to US market time so each bar lands on the right day
    ts = pd.to_datetime(raw["timestamp"], utc=True).dt.tz_convert("America/New_York")
    raw["date"] = ts.dt.tz_localize(None).dt.normalize()
    raw = raw.assign(_ts=ts).sort_values("_ts")

    daily = raw.groupby("date").agg(close=("close", "last"), volume=("volume", "sum"))
    return daily.reset_index()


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


FEATURES = ["ret_1d", "ret_5d", "ma_ratio", "vol_chg", "volatility"]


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
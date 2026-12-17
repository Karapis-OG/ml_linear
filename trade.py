"""Run the linear regression model on all history, then place an Alpaca order.

Long-only logic:
  - predicted next-day return > THRESHOLD and no open position -> buy
  - predicted next-day return < 0 and position is open        -> close it
  - otherwise do nothing

Reads ALPACA_API_KEY, ALPACA_API_SECRET, ALPACA_BASE_URL from the environment.
ALPACA_BASE_URL is optional and defaults to the paper-trading URL.
Set DRY_RUN=1 to print the decision without sending an order.
"""
import os
import sys

import numpy as np
import requests

import linear_regression as lr

THRESHOLD = 0.0        # TEMPORARY test value (buys on any positive prediction); set back to 0.002 afterwards
NOTIONAL_USD = 100     # dollars per trade
DRY_RUN = os.getenv("DRY_RUN", "0") == "1"

# "or" (not a get default) so an empty ALPACA_BASE_URL also falls back to paper
BASE = (os.environ.get("ALPACA_BASE_URL") or "https://paper-api.alpaca.markets/v2").rstrip("/")
HEADERS = {
    "APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"].strip(),
    "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"].strip(),
}


def api(method, path, **kwargs):
    return requests.request(method, f"{BASE}{path}", headers=HEADERS, timeout=30, **kwargs)


def predict_tomorrow() -> float:
    daily = lr.load_data().sort_values("date").reset_index(drop=True)

    # Rebuild features the same way as the model, but keep the latest row (its target is unknown)
    df = daily.copy()
    df["ret_1d"] = df["close"].pct_change()
    df["ret_5d"] = df["close"].pct_change(5)
    df["ma_ratio"] = df["close"] / df["close"].rolling(20).mean() - 1
    df["vol_chg"] = df["volume"].pct_change()
    df["volatility"] = df["ret_1d"].rolling(10).std()
    df["target"] = df["ret_1d"].shift(-1)
    df = df.replace([np.inf, -np.inf], np.nan)

    latest = df.iloc[[-1]][lr.FEATURES]
    train = df.dropna()

    mu, sd = train[lr.FEATURES].mean(), train[lr.FEATURES].std()
    coef = lr.fit_ols(((train[lr.FEATURES] - mu) / sd).to_numpy(), train["target"].to_numpy())
    return float(lr.predict(coef, ((latest - mu) / sd).to_numpy())[0])


def main():
    print("BASE:", BASE, "| DRY_RUN:", DRY_RUN)
    r = api("GET", "/clock")
    print("clock:", r.status_code, r.text[:300])
    if r.status_code != 200:
        print("Could not reach Alpaca (check keys and ALPACA_BASE_URL).")
        sys.exit(1)
    clock = r.json()

    if not clock.get("is_open"):
        print("Market is closed, no trade.")
        return

    pred = predict_tomorrow()
    print(f"{lr.TICKER}: predicted next-day return {pred:.4%}")

    pos = api("GET", f"/positions/{lr.TICKER}")
    has_position = pos.status_code == 200

    if pred > THRESHOLD and not has_position:
        order = {
            "symbol": lr.TICKER,
            "notional": str(NOTIONAL_USD),
            "side": "buy",
            "type": "market",
            "time_in_force": "day",
        }
        print(f"BUY ${NOTIONAL_USD} of {lr.TICKER}")
    elif pred < 0 and has_position:
        print(f"CLOSE position in {lr.TICKER}")
        if DRY_RUN:
            print("DRY_RUN set, position not closed.")
            return
        r = api("DELETE", f"/positions/{lr.TICKER}")
        print(r.status_code, r.text)
        return
    else:
        print("No action.")
        return

    if DRY_RUN:
        print("DRY_RUN set, order not sent:", order)
        return
    r = api("POST", "/orders", json=order)
    print(r.status_code, r.text)
    if r.status_code >= 300:
        sys.exit(1)


if __name__ == "__main__":
    main()
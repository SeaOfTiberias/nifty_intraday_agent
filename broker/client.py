"""
Thin wrapper around the Fyers FyersModel singleton.

Usage
-----
    from broker.client import get_client, get_ltp, get_spot

    fyers = get_client()          # authenticated FyersModel instance
    ltp   = get_ltp("NSE:NIFTY25APR2424200CE")
    spot  = get_spot()            # NIFTY 50 index price
"""

from __future__ import annotations

import pandas as pd
from datetime import datetime, timedelta
from fyers_apiv3 import fyersModel

from broker.auth import get_access_token
from config import FYERS_APP_ID, NIFTY_FY_SYMBOL, DEFAULT_INTERVAL

_client: fyersModel.FyersModel | None = None

# Fyers resolution strings for common intervals
_RESOLUTION_MAP = {"1m": "1", "5m": "5", "15m": "15", "1h": "60", "1d": "D"}


def get_client() -> fyersModel.FyersModel:
    """Return (and lazily create) the authenticated Fyers client."""
    global _client
    if _client is None:
        token = get_access_token()
        _client = fyersModel.FyersModel(
            client_id=FYERS_APP_ID,
            token=token,
            log_path="",
            is_async=False,
        )
    return _client


def get_ltp(symbol: str) -> float:
    """Fetch the last traded price for a Fyers symbol."""
    resp = get_client().quotes({"symbols": symbol})
    if resp.get("code") != 200:
        raise RuntimeError(f"Quote request failed for {symbol}: {resp}")
    return float(resp["d"][0]["v"]["lp"])


def get_spot() -> float:
    """Return the current NIFTY 50 spot price."""
    return get_ltp(NIFTY_FY_SYMBOL)


def fetch_fyers_ohlcv(
    symbol: str = NIFTY_FY_SYMBOL,
    interval: str = DEFAULT_INTERVAL,
    days_back: int = 6,
) -> pd.DataFrame:
    """
    Fetch OHLCV candles from Fyers for use in signal analysis.
    Mirrors the shape of data.fetcher.fetch_ohlcv() so the signal
    engine can use either data source without modification.
    """
    resolution = _RESOLUTION_MAP.get(interval, "5")
    end_dt     = datetime.now()
    start_dt   = end_dt - timedelta(days=days_back)

    data = {
        "symbol":     symbol,
        "resolution": resolution,
        "date_format": "1",
        "range_from": start_dt.strftime("%Y-%m-%d"),
        "range_to":   end_dt.strftime("%Y-%m-%d"),
        "cont_flag":  "1",
    }
    resp = get_client().history(data=data)
    if resp.get("code") != 200:
        raise RuntimeError(f"Fyers history failed: {resp}")

    df = pd.DataFrame(
        resp["candles"],
        columns=["timestamp", "Open", "High", "Low", "Close", "Volume"],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df.set_index("timestamp", inplace=True)
    df.dropna(inplace=True)
    return df

"""
Option strike selection and Fyers symbol resolution.

Strike rules (per spec)
-----------------------
  CE signal → buy ATM - 100  (slightly ITM call, 2 strikes below ATM)
  PE signal → buy ATM + 100  (slightly ITM put,  2 strikes above ATM)

Symbol lookup
-------------
Rather than guessing the Fyers ticker format, we download the official
NSE F&O symbol master CSV and look up the exact string. The file is
cached locally for SYMBOL_MASTER_TTL seconds.
"""

from __future__ import annotations

import io
import os
import time
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd
import requests

from config import (
    NIFTY_STRIKE_STEP,
    CE_STRIKE_OFFSET,
    PE_STRIKE_OFFSET,
    SYMBOL_MASTER_URL,
    SYMBOL_MASTER_CACHE,
    SYMBOL_MASTER_TTL,
)


# ---------------------------------------------------------------------------
# Expiry helper
# ---------------------------------------------------------------------------

def next_expiry(from_date: date | None = None) -> date:
    """
    Return the nearest upcoming NIFTY weekly expiry (Thursday).
    If today is Thursday and it's before 15:25, today's expiry is used;
    otherwise the following Thursday is returned.
    """
    d = from_date or date.today()
    days_ahead = (3 - d.weekday()) % 7   # 3 = Thursday
    if days_ahead == 0:
        now = time.localtime()
        cutoff_passed = (now.tm_hour > 15) or (now.tm_hour == 15 and now.tm_min >= 25)
        if cutoff_passed:
            days_ahead = 7
    return d + timedelta(days=days_ahead)


# ---------------------------------------------------------------------------
# Symbol master
# ---------------------------------------------------------------------------

def _refresh_symbol_master() -> pd.DataFrame:
    """Download and cache the Fyers NSE F&O symbol master CSV."""
    print("Downloading Fyers NSE F&O symbol master …")
    resp = requests.get(SYMBOL_MASTER_URL, timeout=30)
    resp.raise_for_status()

    # The CSV ships with a header row; column positions that matter:
    #   col 7 → expiry_date   (DD-Mon-YYYY, e.g. "25-Apr-2024")
    #   col 13 → underlying_symbol  (e.g. "NIFTY")
    #   col 15 → strike_price
    #   col 16 → option_type  ("CE" / "PE")
    #   col 9  → symbol_ticker  (bare ticker like "NIFTY25APR2424200CE")
    #   col 10 → exchange       ("NSE")
    df = pd.read_csv(io.StringIO(resp.text), header=0, low_memory=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df.to_csv(SYMBOL_MASTER_CACHE, index=False)
    return df


def _load_symbol_master() -> pd.DataFrame:
    if os.path.exists(SYMBOL_MASTER_CACHE):
        age = time.time() - os.path.getmtime(SYMBOL_MASTER_CACHE)
        if age < SYMBOL_MASTER_TTL:
            return pd.read_csv(SYMBOL_MASTER_CACHE, low_memory=False)
    return _refresh_symbol_master()


# ---------------------------------------------------------------------------
# ATM / strike calculation
# ---------------------------------------------------------------------------

def atm_strike(spot: float) -> int:
    """Round spot price to the nearest valid NIFTY strike."""
    return round(spot / NIFTY_STRIKE_STEP) * NIFTY_STRIKE_STEP


def target_strike(spot: float, direction: str) -> int:
    """
    Return the strike to trade.
      CE → ATM + CE_STRIKE_OFFSET  (e.g. ATM - 100)
      PE → ATM + PE_STRIKE_OFFSET  (e.g. ATM + 100)
    """
    atm = atm_strike(spot)
    offset = CE_STRIKE_OFFSET if direction.upper() == "CE" else PE_STRIKE_OFFSET
    return atm + offset


# ---------------------------------------------------------------------------
# Symbol resolution
# ---------------------------------------------------------------------------

def resolve_option_symbol(
    strike: int,
    option_type: str,
    expiry: date | None = None,
    underlying: str = "NIFTY",
) -> str:
    """
    Look up the exact Fyers symbol for a NIFTY option from the symbol master.

    Returns a string like 'NSE:NIFTY25APR2424200CE'.
    Raises ValueError if no match is found (wrong expiry / strike).
    """
    exp = expiry or next_expiry()
    exp_str = exp.strftime("%-d-%b-%Y") if os.name != "nt" else exp.strftime("%#d-%b-%Y")
    # e.g. "25-Apr-2024"

    df = _load_symbol_master()

    # Normalise the columns we need (names vary slightly between CSV versions)
    col_map = {}
    for col in df.columns:
        lc = col.lower()
        if "expiry" in lc:
            col_map["expiry"] = col
        elif "underlying" in lc and "scrip" not in lc and "token" not in lc:
            col_map["underlying"] = col
        elif "strike" in lc:
            col_map["strike"] = col
        elif "option" in lc and "type" in lc:
            col_map["option_type"] = col
        elif "symbol" in lc and "ticker" in lc:
            col_map["ticker"] = col
        elif "exchange" in lc and "instrument" not in lc and "segment" not in lc:
            col_map["exchange"] = col

    required = {"expiry", "underlying", "strike", "option_type", "ticker", "exchange"}
    missing  = required - col_map.keys()
    if missing:
        raise RuntimeError(
            f"Symbol master is missing expected columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    mask = (
        (df[col_map["underlying"]].str.upper() == underlying.upper())
        & (df[col_map["expiry"]].str.strip().str.upper() == exp_str.upper())
        & (df[col_map["strike"]].astype(float) == float(strike))
        & (df[col_map["option_type"]].str.upper() == option_type.upper())
    )
    matches = df[mask]

    if matches.empty:
        raise ValueError(
            f"No symbol found for {underlying} {exp_str} strike={strike} {option_type}.\n"
            "Possible causes:\n"
            "  • The expiry date is wrong (run next_expiry() to check).\n"
            "  • The strike doesn't exist (NIFTY steps are ₹50).\n"
            "  • The symbol master cache is stale — delete "
            f"  '{SYMBOL_MASTER_CACHE}' and retry."
        )

    row      = matches.iloc[0]
    exchange = str(row[col_map["exchange"]]).strip()
    ticker   = str(row[col_map["ticker"]]).strip()
    return f"{exchange}:{ticker}"


# ---------------------------------------------------------------------------
# Convenience entry point
# ---------------------------------------------------------------------------

def select_option(spot: float, direction: str) -> tuple[str, int, date]:
    """
    Given the current spot price and signal direction ('CE' or 'PE'),
    return (fyers_symbol, strike, expiry_date).
    """
    strike = target_strike(spot, direction)
    expiry = next_expiry()
    symbol = resolve_option_symbol(strike, direction, expiry)
    return symbol, strike, expiry

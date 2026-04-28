"""
Black-Scholes option pricing for backtest estimation.

IMPORTANT LIMITATION
--------------------
Actual option market prices are driven by *implied* volatility, which
typically differs significantly from the historical volatility used here.
Treat backtested P&L as directional evidence (does the strategy find edge?)
rather than a precise forecast of real returns.

The model does NOT account for:
  • Bid-ask spread (typically ₹1–5 for liquid NIFTY options)
  • Impact on premium from vega / term structure
  • Early exercise (moot for index options in practice)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from datetime import date, timedelta
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Expiry helpers
# ---------------------------------------------------------------------------

def next_expiry(d: date) -> date:
    """Return the next Thursday (NIFTY weekly expiry) from date d."""
    days = (3 - d.weekday()) % 7
    return d + timedelta(days=days if days else 7)


def years_to_expiry(bar_date: date) -> float:
    """Calendar days to the nearest Thursday expiry, expressed as a year fraction."""
    exp  = next_expiry(bar_date)
    days = max((exp - bar_date).days, 1)   # floor at 1 day
    return days / 365.0


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------

def rolling_vol_series(close: pd.Series, window: int = 20, bars_per_day: int = 75) -> pd.Series:
    """
    Annualised historical vol as a precomputed series (one value per bar).
    Uses 20-bar rolling std of log-returns × √(bars_per_day × 252).
    NaN-filled values before the window are replaced with a 15% default.
    """
    log_ret = np.log(close / close.shift(1))
    vol     = log_ret.rolling(window).std() * np.sqrt(bars_per_day * 252)
    return vol.fillna(0.15)


# ---------------------------------------------------------------------------
# Black-Scholes pricer
# ---------------------------------------------------------------------------

def bs_price(
    spot:        float,
    strike:      float,
    T:           float,   # years to expiry
    sigma:       float,   # annualised vol
    r:           float = 0.065,  # risk-free rate (India repo ~ 6.5%)
    option_type: str   = "CE",
) -> float:
    """
    European Black-Scholes option price.

    Returns at least ₹0.01 (options cannot trade at zero on NSE).
    Handles edge cases: zero / negative T, zero vol.
    """
    if T <= 0:
        intrinsic = spot - strike if option_type == "CE" else strike - spot
        return max(float(intrinsic), 0.01)

    sigma = max(sigma, 1e-6)
    d1 = (np.log(spot / strike) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "CE":
        px = spot * norm.cdf(d1) - strike * np.exp(-r * T) * norm.cdf(d2)
    else:
        px = strike * np.exp(-r * T) * norm.cdf(-d2) - spot * norm.cdf(-d1)

    return max(float(px), 0.01)

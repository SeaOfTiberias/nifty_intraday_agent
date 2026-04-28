"""
Walk-forward backtest engine.

Performance design
------------------
All indicators (EMA, MACD, CCI, RSI, vol, ATR) are precomputed on the
full dataset in O(n) time using vectorised pandas/numpy.  The walk-forward
loop then only does O(1) index lookups per bar — no recomputation.

This is equivalent to rolling-window computation because every indicator
used here is *causal* (each value depends only on past bars), so computing
on the full dataset gives identical values to computing on df[:i+1].

Simulation rules
----------------
• Signal evaluated at bar close; entry at same bar's close (liquid market)
• Option priced with Black-Scholes + rolling 20-bar historical vol
• Trail logic (from risk/trail.py) is applied bar-by-bar on the repriced premium
• Position force-closed at the last bar of each trading day (no overnight)
• Cooldown of `signal_cooldown_bars` bars after each exit before re-entry
• Maximum `max_trades_per_day` entries per calendar day
• Slippage is NOT modelled explicitly; use `transaction_cost_per_lot` to
  approximate brokerage + STT + exchange fees (typically ₹50–100 per lot)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from backtest.pricing import bs_price, years_to_expiry, rolling_vol_series
from config import (
    EMA_FAST, EMA_SLOW,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    CCI_PERIOD, CCI_MA_PERIOD,
    RSI_PERIOD, RSI_MA_PERIOD,
    NIFTY_STRIKE_STEP, CE_STRIKE_OFFSET, PE_STRIKE_OFFSET,
    NIFTY_LOT_SIZE, ACCOUNT_CAPITAL,
    MAX_TRADES_PER_DAY, MIN_SIGNAL_SCORE, SIGNAL_WEIGHTS, CROSSOVER_LOOKBACK,
)
from indicators import ema, compute_macd, cci_with_ma, rsi_with_ma
from risk.sizing import compute_lots
from risk.trail  import TrailState, init_trail, update_trail

log = logging.getLogger(__name__)

# Bars needed before the slowest indicator produces valid output
_WARMUP = EMA_SLOW + CCI_PERIOD + CCI_MA_PERIOD + 20   # ~150 bars for 5m


# ---------------------------------------------------------------------------
# Trade record
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    entry_idx:     int
    exit_idx:      int
    direction:     str          # "CE" or "PE"
    strike:        int
    entry_spot:    float
    exit_spot:     float
    entry_premium: float
    exit_premium:  float
    lots:          int
    lot_size:      int
    gross_pnl:     float        # (exit − entry) × lots × lot_size
    costs:         float        # transaction_cost_per_lot × lots × 2 sides
    net_pnl:       float
    close_reason:  str
    entry_time:    str = ""
    exit_time:     str = ""
    duration_bars: int = 0
    signal_score:  float = 0.0

    @property
    def prem_return_pct(self) -> float:
        """Premium return: (exit−entry)/entry."""
        return (self.exit_premium - self.entry_premium) / max(self.entry_premium, 0.01)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _atm(spot: float) -> int:
    return round(spot / NIFTY_STRIKE_STEP) * NIFTY_STRIKE_STEP


def _strike(spot: float, direction: str) -> int:
    return _atm(spot) + (CE_STRIKE_OFFSET if direction == "CE" else PE_STRIKE_OFFSET)


def _crossover(fast: pd.Series, slow: pd.Series, i: int) -> int:
    """
    Scan CROSSOVER_LOOKBACK bars ending at i for a crossover event.
    Returns 1 (fast crossed above slow), −1 (crossed below), 0 (none).
    """
    lb = CROSSOVER_LOOKBACK
    for k in range(1, lb + 1):
        ci, pi = i - k + 1, i - k
        if pi < 0:
            break
        f_ci, f_pi = fast.iloc[ci], fast.iloc[pi]
        s_ci, s_pi = slow.iloc[ci], slow.iloc[pi]
        if any(pd.isna([f_ci, f_pi, s_ci, s_pi])):
            break
        if f_ci > s_ci and f_pi <= s_pi:
            return 1
        if f_ci < s_ci and f_pi >= s_pi:
            return -1
    return 0


def _score_bar(
    i:        int,
    ema_f:    pd.Series, ema_s:    pd.Series,
    macd_l:   pd.Series, sig_l:    pd.Series, hist:   pd.Series,
    cci_v:    pd.Series, cci_ma:   pd.Series,
    rsi_v:    pd.Series, rsi_ma:   pd.Series,
) -> tuple[float, float]:
    """
    Replicate the engine.py scoring logic at a single bar index.
    Returns (ce_score, pe_score), each in [0, 1].
    """
    # EMA
    cross_e    = _crossover(ema_f, ema_s, i)
    bull_e     = ema_f.iloc[i] > ema_s.iloc[i]
    if cross_e == 1:    ed, es = "CE", 1.00
    elif cross_e == -1: ed, es = "PE", 1.00
    elif bull_e:        ed, es = "CE", 0.55
    else:               ed, es = "PE", 0.55

    # MACD
    cross_m    = _crossover(macd_l, sig_l, i)
    bull_m     = macd_l.iloc[i] > sig_l.iloc[i]
    hist_up    = hist.iloc[i] > hist.iloc[i - 1] if i > 0 else False
    if cross_m == 1:               md, ms = "CE", 1.00
    elif cross_m == -1:            md, ms = "PE", 1.00
    elif bull_m and hist_up:       md, ms = "CE", 0.75
    elif bull_m:                   md, ms = "CE", 0.45
    elif not bull_m and not hist_up: md, ms = "PE", 0.75
    else:                          md, ms = "PE", 0.45

    # CCI
    cross_c    = _crossover(cci_v, cci_ma, i)
    cv         = float(cci_v.iloc[i])
    bull_c     = cv > float(cci_ma.iloc[i])
    if cross_c == 1:                cd, cs = "CE", 1.00
    elif cross_c == -1:             cd, cs = "PE", 1.00
    elif bull_c and cv > 100:       cd, cs = "CE", 0.85
    elif bull_c:                    cd, cs = "CE", 0.55
    elif not bull_c and cv < -100:  cd, cs = "PE", 0.85
    else:                           cd, cs = "PE", 0.55

    # RSI
    cross_r    = _crossover(rsi_v, rsi_ma, i)
    rv         = float(rsi_v.iloc[i])
    bull_r     = rv > float(rsi_ma.iloc[i])
    if cross_r == 1:                rd, rs = "CE", 1.00
    elif cross_r == -1:             rd, rs = "PE", 1.00
    elif bull_r and rv < 70:        rd, rs = "CE", 0.80
    elif bull_r:                    rd, rs = "CE", 0.40
    elif not bull_r and rv > 30:    rd, rs = "PE", 0.80
    else:                           rd, rs = "PE", 0.40

    rows = [
        (ed, es, SIGNAL_WEIGHTS["ema_cross"]),
        (md, ms, SIGNAL_WEIGHTS["macd"]),
        (cd, cs, SIGNAL_WEIGHTS["cci"]),
        (rd, rs, SIGNAL_WEIGHTS["rsi"]),
    ]
    ce = sum(w * s for d, s, w in rows if d == "CE")
    pe = sum(w * s for d, s, w in rows if d == "PE")
    return ce, pe


def _is_last_bar_of_day(df: pd.DataFrame, i: int) -> bool:
    """True if bar i is the last bar of its calendar day."""
    if i >= len(df) - 1:
        return True
    d_curr = df.index[i].date()     if hasattr(df.index[i], "date") else str(df.index[i])[:10]
    d_next = df.index[i + 1].date() if hasattr(df.index[i + 1], "date") else str(df.index[i + 1])[:10]
    return d_curr != d_next


def _bar_date(df: pd.DataFrame, i: int) -> date:
    ts = df.index[i]
    return ts.date() if hasattr(ts, "date") else date.today()


# ---------------------------------------------------------------------------
# Core record helper
# ---------------------------------------------------------------------------

def _close_trade(
    trades:    list[Trade],
    pos:       dict,
    exit_i:    int,
    exit_spot: float,
    exit_prem: float,
    lot_size:  int,
    cost_lot:  float,
    exit_time: str,
    reason:    str,
) -> None:
    lots  = pos["lots"]
    gross = (exit_prem - pos["entry_premium"]) * lots * lot_size
    costs = cost_lot * lots * 2

    trades.append(Trade(
        entry_idx     = pos["entry_idx"],
        exit_idx      = exit_i,
        direction     = pos["direction"],
        strike        = pos["strike"],
        entry_spot    = pos["entry_spot"],
        exit_spot     = exit_spot,
        entry_premium = pos["entry_premium"],
        exit_premium  = exit_prem,
        lots          = lots,
        lot_size      = lot_size,
        gross_pnl     = gross,
        costs         = costs,
        net_pnl       = gross - costs,
        close_reason  = reason,
        entry_time    = pos["entry_time"],
        exit_time     = exit_time,
        duration_bars = exit_i - pos["entry_idx"],
        signal_score  = pos.get("score", 0.0),
    ))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_backtest(
    df:                         pd.DataFrame,
    capital:                    float = ACCOUNT_CAPITAL,
    lot_size:                   int   = NIFTY_LOT_SIZE,
    max_trades_per_day:         int   = MAX_TRADES_PER_DAY,
    transaction_cost_per_lot:   float = 75.0,
    risk_free_rate:             float = 0.065,
    bars_per_day:               int   = 75,
    signal_cooldown_bars:       int   = 5,
) -> list[Trade]:
    """
    Walk-forward backtest.

    Parameters
    ----------
    df                       : OHLCV dataframe (index = datetime, cols: Open/High/Low/Close/Volume)
    capital                  : simulated capital for lot sizing
    lot_size                 : units per lot (NIFTY = 75)
    max_trades_per_day       : entries allowed per calendar day
    transaction_cost_per_lot : ₹ per lot per side (brokerage + STT ≈ ₹50–100)
    risk_free_rate           : annual RFR for Black-Scholes (India ≈ 6.5%)
    bars_per_day             : bars in one full trading session (5m → 75)
    signal_cooldown_bars     : bars to skip re-entry after closing a trade

    Returns
    -------
    list[Trade]
    """
    n = len(df)
    if n < _WARMUP + 20:
        raise ValueError(f"Need ≥ {_WARMUP + 20} bars; got {n}. Use a wider period.")

    # ── Precompute indicators (O(n)) ─────────────────────────────────────
    log.info("Precomputing indicators on %d bars …", n)
    ema_f = ema(df["Close"], EMA_FAST)
    ema_s = ema(df["Close"], EMA_SLOW)
    ml, sl, hist = compute_macd(df["Close"], MACD_FAST, MACD_SLOW, MACD_SIGNAL)
    cci_v, cci_ma = cci_with_ma(df["High"], df["Low"], df["Close"], CCI_PERIOD, CCI_MA_PERIOD)
    rsi_v, rsi_ma = rsi_with_ma(df["Close"], RSI_PERIOD, RSI_MA_PERIOD)

    vol_s = rolling_vol_series(df["Close"], window=20, bars_per_day=bars_per_day)

    tr_s  = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift(1)).abs(),
        (df["Low"]  - df["Close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr_s = tr_s.rolling(14).mean()

    # ── Walk-forward loop (O(n)) ─────────────────────────────────────────
    trades:      list[Trade]   = []
    pos:         dict | None   = None
    trail_state: TrailState | None = None
    cooldown:    int           = 0
    today_str:   str           = ""
    today_count: int           = 0

    log.info("Walk-forward pass starting at bar %d …", _WARMUP)

    for i in range(_WARMUP, n):
        spot = float(df["Close"].iloc[i])
        ts   = df.index[i]
        day  = str(_bar_date(df, i))
        σ    = float(vol_s.iloc[i])
        T    = years_to_expiry(_bar_date(df, i))
        ts_s = str(ts)

        if day != today_str:
            today_str   = day
            today_count = 0

        last_of_day = _is_last_bar_of_day(df, i)

        # ── In-position: reprice → trail → check exit ────────────────────
        if pos is not None:
            curr_p = bs_price(spot, pos["strike"], T, σ, risk_free_rate, pos["direction"])
            update_trail(trail_state, curr_p)

            exit_reason = None
            if trail_state.is_closed:
                exit_reason = trail_state.close_reason
            elif last_of_day:
                exit_reason = "END OF DAY"

            if exit_reason:
                _close_trade(trades, pos, i, spot, curr_p, lot_size,
                             transaction_cost_per_lot, ts_s, exit_reason)
                pos         = None
                trail_state = None
                cooldown    = 0 if last_of_day else signal_cooldown_bars

        # ── No position: check for signal → enter ────────────────────────
        else:
            if last_of_day or cooldown > 0 or today_count >= max_trades_per_day:
                cooldown = max(0, cooldown - 1)
                continue

            # Skip bar if any core indicator is NaN
            if pd.isna([ema_f.iloc[i], ema_s.iloc[i], ml.iloc[i],
                        cci_v.iloc[i], cci_ma.iloc[i],
                        rsi_v.iloc[i], rsi_ma.iloc[i]]).any():
                continue

            ce_sc, pe_sc = _score_bar(i, ema_f, ema_s, ml, sl, hist, cci_v, cci_ma, rsi_v, rsi_ma)

            direction = score = None
            if ce_sc >= pe_sc and ce_sc >= MIN_SIGNAL_SCORE:
                direction, score = "CE", ce_sc
            elif pe_sc > ce_sc and pe_sc >= MIN_SIGNAL_SCORE:
                direction, score = "PE", pe_sc

            if direction:
                strike  = _strike(spot, direction)
                entry_p = bs_price(spot, strike, T, σ, risk_free_rate, direction)
                lots    = compute_lots(entry_p, capital, lot_size=lot_size)
                atr_val = float(atr_s.iloc[i]) if not np.isnan(atr_s.iloc[i]) else None

                trail_state = init_trail(entry_p, underlying_atr=atr_val)
                pos = {
                    "entry_idx":     i,
                    "direction":     direction,
                    "strike":        strike,
                    "entry_spot":    spot,
                    "entry_premium": entry_p,
                    "lots":          lots,
                    "entry_time":    ts_s,
                    "score":         score,
                }
                today_count += 1
                log.debug(
                    "ENTER %s  bar=%d  spot=%.1f  K=%d  prem=%.2f  lots=%d  score=%.0f%%",
                    direction, i, spot, strike, entry_p, lots, score * 100,
                )

    # Close any position still open at end of data
    if pos is not None:
        i    = n - 1
        spot = float(df["Close"].iloc[i])
        σ    = float(vol_s.iloc[i])
        T    = years_to_expiry(_bar_date(df, i))
        curr_p = bs_price(spot, pos["strike"], T, σ, risk_free_rate, pos["direction"])
        _close_trade(trades, pos, i, spot, curr_p, lot_size,
                     transaction_cost_per_lot, str(df.index[i]), "END OF DATA")

    log.info("Backtest complete. Trades: %d", len(trades))
    return trades

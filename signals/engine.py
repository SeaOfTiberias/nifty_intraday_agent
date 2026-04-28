"""
Composite signal engine.

Each indicator contributes a directional bias (CE/PE) with a strength
score (0–1). The engine computes a weighted score and emits a trade
signal when the score exceeds MIN_SIGNAL_SCORE.

Indicator weights (configurable in config.py):
  EMA crossover  30%   – trend direction
  MACD           30%   – momentum confirmation
  CCI + MA       20%   – mean-reversion / trend strength
  RSI + MA       20%   – momentum overbought/oversold filter
"""

from __future__ import annotations

import pandas as pd

from config import (
    EMA_FAST, EMA_SLOW,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    CCI_PERIOD, CCI_MA_PERIOD,
    RSI_PERIOD, RSI_MA_PERIOD,
    SIGNAL_WEIGHTS, MIN_SIGNAL_SCORE, CROSSOVER_LOOKBACK,
)
from indicators import (
    ema, recent_crossover,
    compute_macd,
    cci_with_ma,
    rsi_with_ma,
)
from .types import Direction, IndicatorResult, TradeSignal

# Minimum bars needed before the slowest indicator is reliable
_MIN_BARS = EMA_SLOW + CCI_PERIOD + CCI_MA_PERIOD + 10


# ---------------------------------------------------------------------------
# Per-indicator analysis helpers
# ---------------------------------------------------------------------------

def _analyze_ema(df: pd.DataFrame) -> IndicatorResult:
    fast = ema(df["Close"], EMA_FAST)
    slow = ema(df["Close"], EMA_SLOW)

    curr_fast, curr_slow = fast.iloc[-1], slow.iloc[-1]
    cross   = recent_crossover(fast, slow, CROSSOVER_LOOKBACK)
    bullish = curr_fast > curr_slow

    if cross == 1:
        direction, strength = Direction.CE, 1.0
        desc = f"5 EMA crossed ABOVE 40 EMA ({curr_fast:.2f} vs {curr_slow:.2f}) — fresh bullish cross"
    elif cross == -1:
        direction, strength = Direction.PE, 1.0
        desc = f"5 EMA crossed BELOW 40 EMA ({curr_fast:.2f} vs {curr_slow:.2f}) — fresh bearish cross"
    elif bullish:
        direction, strength = Direction.CE, 0.55
        desc = f"5 EMA above 40 EMA ({curr_fast:.2f} vs {curr_slow:.2f}) — trend bullish, no recent cross"
    else:
        direction, strength = Direction.PE, 0.55
        desc = f"5 EMA below 40 EMA ({curr_fast:.2f} vs {curr_slow:.2f}) — trend bearish, no recent cross"

    return IndicatorResult(
        name="ema_cross", direction=direction, strength=strength,
        description=desc, values={"ema_fast": curr_fast, "ema_slow": curr_slow},
    )


def _analyze_macd(df: pd.DataFrame) -> IndicatorResult:
    macd_line, signal_line, histogram = compute_macd(
        df["Close"], MACD_FAST, MACD_SLOW, MACD_SIGNAL
    )

    curr_macd = macd_line.iloc[-1]
    curr_sig  = signal_line.iloc[-1]
    curr_hist = histogram.iloc[-1]
    prev_hist = histogram.iloc[-2]

    cross       = recent_crossover(macd_line, signal_line, CROSSOVER_LOOKBACK)
    bullish     = curr_macd > curr_sig
    hist_rising = curr_hist > prev_hist

    if cross == 1:
        direction, strength = Direction.CE, 1.0
        desc = f"MACD crossed above Signal (hist={curr_hist:.4f}) — momentum flip bullish"
    elif cross == -1:
        direction, strength = Direction.PE, 1.0
        desc = f"MACD crossed below Signal (hist={curr_hist:.4f}) — momentum flip bearish"
    elif bullish and hist_rising:
        direction, strength = Direction.CE, 0.75
        desc = f"MACD above Signal, histogram expanding (hist={curr_hist:.4f}) — building momentum"
    elif bullish and not hist_rising:
        direction, strength = Direction.CE, 0.45
        desc = f"MACD above Signal, histogram shrinking (hist={curr_hist:.4f}) — fading momentum"
    elif not bullish and not hist_rising:
        direction, strength = Direction.PE, 0.75
        desc = f"MACD below Signal, histogram expanding negative (hist={curr_hist:.4f}) — selling pressure"
    else:
        direction, strength = Direction.PE, 0.45
        desc = f"MACD below Signal, histogram recovering (hist={curr_hist:.4f}) — easing downside"

    return IndicatorResult(
        name="macd", direction=direction, strength=strength,
        description=desc,
        values={"macd": curr_macd, "signal": curr_sig, "histogram": curr_hist},
    )


def _analyze_cci(df: pd.DataFrame) -> IndicatorResult:
    cci_vals, cci_ma = cci_with_ma(
        df["High"], df["Low"], df["Close"], CCI_PERIOD, CCI_MA_PERIOD
    )

    curr_cci = cci_vals.iloc[-1]
    curr_ma  = cci_ma.iloc[-1]
    cross    = recent_crossover(cci_vals, cci_ma, CROSSOVER_LOOKBACK)
    bullish  = curr_cci > curr_ma

    if cross == 1:
        direction, strength = Direction.CE, 1.0
        desc = f"CCI({CCI_PERIOD}) crossed above MA({CCI_MA_PERIOD}) — bullish shift (CCI={curr_cci:.1f})"
    elif cross == -1:
        direction, strength = Direction.PE, 1.0
        desc = f"CCI({CCI_PERIOD}) crossed below MA({CCI_MA_PERIOD}) — bearish shift (CCI={curr_cci:.1f})"
    elif bullish and curr_cci > 100:
        direction, strength = Direction.CE, 0.85
        desc = f"CCI above MA and >100 — confirmed bullish trend strength (CCI={curr_cci:.1f})"
    elif bullish:
        direction, strength = Direction.CE, 0.55
        desc = f"CCI above MA but below 100 — mild bullish bias (CCI={curr_cci:.1f})"
    elif not bullish and curr_cci < -100:
        direction, strength = Direction.PE, 0.85
        desc = f"CCI below MA and <-100 — confirmed bearish trend strength (CCI={curr_cci:.1f})"
    else:
        direction, strength = Direction.PE, 0.55
        desc = f"CCI below MA but above -100 — mild bearish bias (CCI={curr_cci:.1f})"

    return IndicatorResult(
        name="cci", direction=direction, strength=strength,
        description=desc, values={"cci": curr_cci, "cci_ma": curr_ma},
    )


def _analyze_rsi(df: pd.DataFrame) -> IndicatorResult:
    rsi_vals, rsi_ma = rsi_with_ma(df["Close"], RSI_PERIOD, RSI_MA_PERIOD)

    curr_rsi = rsi_vals.iloc[-1]
    curr_ma  = rsi_ma.iloc[-1]
    cross    = recent_crossover(rsi_vals, rsi_ma, CROSSOVER_LOOKBACK)
    bullish  = curr_rsi > curr_ma

    if cross == 1:
        direction, strength = Direction.CE, 1.0
        desc = f"RSI({RSI_PERIOD}) crossed above MA({RSI_MA_PERIOD}) — upward momentum (RSI={curr_rsi:.1f})"
    elif cross == -1:
        direction, strength = Direction.PE, 1.0
        desc = f"RSI({RSI_PERIOD}) crossed below MA({RSI_MA_PERIOD}) — downward momentum (RSI={curr_rsi:.1f})"
    elif bullish and curr_rsi < 70:
        direction, strength = Direction.CE, 0.80
        desc = f"RSI above MA, not overbought — room to rally (RSI={curr_rsi:.1f})"
    elif bullish and curr_rsi >= 70:
        direction, strength = Direction.CE, 0.40
        desc = f"RSI above MA but overbought — caution, limited upside (RSI={curr_rsi:.1f})"
    elif not bullish and curr_rsi > 30:
        direction, strength = Direction.PE, 0.80
        desc = f"RSI below MA, not oversold — downside intact (RSI={curr_rsi:.1f})"
    else:
        direction, strength = Direction.PE, 0.40
        desc = f"RSI below MA but oversold — potential bounce, caution on PE (RSI={curr_rsi:.1f})"

    return IndicatorResult(
        name="rsi", direction=direction, strength=strength,
        description=desc, values={"rsi": curr_rsi, "rsi_ma": curr_ma},
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_signal(df: pd.DataFrame) -> TradeSignal:
    """
    Analyse the most recent bar of *df* and return a composite TradeSignal.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV dataframe with columns Open, High, Low, Close, Volume.
        Must have at least _MIN_BARS rows for reliable indicator values.

    Returns
    -------
    TradeSignal with direction CE / PE / NEUTRAL.
    """
    if len(df) < _MIN_BARS:
        raise ValueError(
            f"Need at least {_MIN_BARS} bars; got {len(df)}. "
            "Widen the fetch period or use a longer interval."
        )

    results = [
        _analyze_ema(df),
        _analyze_macd(df),
        _analyze_cci(df),
        _analyze_rsi(df),
    ]

    ce_score = sum(
        SIGNAL_WEIGHTS[r.name] * r.strength
        for r in results if r.direction == Direction.CE
    )
    pe_score = sum(
        SIGNAL_WEIGHTS[r.name] * r.strength
        for r in results if r.direction == Direction.PE
    )

    if ce_score >= pe_score and ce_score >= MIN_SIGNAL_SCORE:
        direction      = Direction.CE
        score          = ce_score
        recommendation = f"BUY CALL (CE) — {ce_score:.0%} bullish confluence"
    elif pe_score > ce_score and pe_score >= MIN_SIGNAL_SCORE:
        direction      = Direction.PE
        score          = pe_score
        recommendation = f"BUY PUT (PE) — {pe_score:.0%} bearish confluence"
    else:
        direction      = Direction.NEUTRAL
        score          = max(ce_score, pe_score)
        recommendation = (
            f"WAIT — insufficient confluence "
            f"(CE {ce_score:.0%} / PE {pe_score:.0%})"
        )

    return TradeSignal(
        timestamp       = df.index[-1],
        spot_price      = df["Close"].iloc[-1],
        direction       = direction,
        score           = score,
        indicators      = results,
        recommendation  = recommendation,
    )

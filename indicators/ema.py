import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """Standard exponential moving average."""
    return series.ewm(span=period, adjust=False).mean()


def recent_crossover(fast: pd.Series, slow: pd.Series, lookback: int = 3) -> int:
    """
    Scan the last `lookback` bars for a crossover event.

    Returns
    -------
     1  : fast crossed *above* slow (bullish)
    -1  : fast crossed *below* slow (bearish)
     0  : no crossover within the lookback window
    """
    n = len(fast)
    for i in range(1, lookback + 1):
        curr_idx = n - i
        prev_idx = n - i - 1
        if prev_idx < 0:
            break
        curr_above = fast.iloc[curr_idx] > slow.iloc[curr_idx]
        prev_above = fast.iloc[prev_idx] > slow.iloc[prev_idx]
        if curr_above and not prev_above:
            return 1
        if not curr_above and prev_above:
            return -1
    return 0

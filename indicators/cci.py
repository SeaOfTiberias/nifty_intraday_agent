import pandas as pd


def compute_cci(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 34,
) -> pd.Series:
    """Commodity Channel Index using Lambert's 0.015 constant."""
    tp = (high + low + close) / 3
    sma = tp.rolling(period).mean()
    mean_dev = tp.rolling(period).apply(
        lambda x: (abs(x - x.mean())).mean(), raw=True
    )
    return (tp - sma) / (0.015 * mean_dev)


def cci_with_ma(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    cci_period: int = 34,
    ma_period: int = 52,
) -> tuple[pd.Series, pd.Series]:
    """
    CCI(cci_period) with a simple MA(ma_period) overlay — mirrors the
    chart study: ma(52, Result(CCI 34, ma)).

    Returns
    -------
    (cci, ma_of_cci)
    """
    cci = compute_cci(high, low, close, cci_period)
    ma  = cci.rolling(ma_period).mean()
    return cci, ma

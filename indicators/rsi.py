import pandas as pd


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI using Wilder's smoothing (alpha = 1/period)."""
    delta    = close.diff()
    gain     = delta.where(delta > 0, 0.0)
    loss     = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


def rsi_with_ma(
    close: pd.Series,
    rsi_period: int = 14,
    ma_period: int = 21,
) -> tuple[pd.Series, pd.Series]:
    """
    RSI(rsi_period) with a simple MA(ma_period) overlay — mirrors the
    chart study: ma(21, RSI rsi(14)).

    Returns
    -------
    (rsi, ma_of_rsi)
    """
    rsi = compute_rsi(close, rsi_period)
    ma  = rsi.rolling(ma_period).mean()
    return rsi, ma

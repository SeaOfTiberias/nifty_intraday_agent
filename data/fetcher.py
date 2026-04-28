import pandas as pd
import yfinance as yf

from config import NIFTY_YF_SYMBOL, DEFAULT_INTERVAL, DEFAULT_PERIOD


def fetch_ohlcv(
    symbol: str = NIFTY_YF_SYMBOL,
    interval: str = DEFAULT_INTERVAL,
    period: str = DEFAULT_PERIOD,
) -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance.

    For NIFTY 50 use symbol "^NSEI".
    For Bank NIFTY use "^NSEBANK".
    yfinance limits 5m data to the last 60 days.
    """
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, interval=interval)

    if df.empty:
        raise ValueError(
            f"No data returned for '{symbol}'. "
            "Check your internet connection and that the market is open."
        )

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(inplace=True)
    df.index = pd.to_datetime(df.index)
    return df

"""
Session helpers — market hours, pre-trade checks.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime

from config import MARKET_OPEN, MARKET_CLOSE, FORCE_CLOSE_TIME

log = logging.getLogger(__name__)


def _now_time():
    return datetime.now().time()


def is_market_open() -> bool:
    return MARKET_OPEN <= _now_time() <= MARKET_CLOSE


def is_force_close_time() -> bool:
    return _now_time() >= FORCE_CLOSE_TIME


def seconds_to_open() -> float:
    """Return seconds until market opens (0 if already open)."""
    now  = datetime.now()
    open_today = now.replace(
        hour=MARKET_OPEN.hour, minute=MARKET_OPEN.minute, second=0, microsecond=0
    )
    delta = (open_today - now).total_seconds()
    return max(0.0, delta)


def wait_for_market(poll: int = 30) -> None:
    """Block until market is open, logging a countdown."""
    secs = seconds_to_open()
    if secs > 0:
        log.info("Market opens in %.0f minutes. Waiting …", secs / 60)
    while not is_market_open():
        time.sleep(poll)
        log.info("Waiting for market open … [%s]", datetime.now().strftime("%H:%M:%S"))


def verify_broker_connection() -> float:
    """
    Confirm the Fyers connection is alive and return the current NIFTY spot.
    Importing here to keep session.py importable without broker credentials
    (e.g., in analysis-only mode).
    """
    from broker.client import get_spot
    spot = get_spot()
    log.info("Broker connection OK.  NIFTY spot @ %.2f", spot)
    return spot

"""
Main intraday trading loop — finite state machine.

States
------
  IDLE        No open position. Evaluate signals every SIGNAL_CHECK_INTERVAL s.
  IN_TRADE    Position is open. Check LTP and trail every POSITION_CHECK_INTERVAL s.
  DONE        Max trades reached or force-close time passed. Sleep until session ends.

Transitions
-----------
  IDLE → IN_TRADE    Signal fires, order placed and fill confirmed.
  IN_TRADE → IDLE    Trail/target/max-loss hit and close order confirmed.
  Any → DONE         Force-close time reached or max daily trades exhausted.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum, auto
from typing import Optional

import numpy as np

from broker.client  import get_ltp, get_spot, fetch_fyers_ohlcv
from broker.options import select_option
from broker.orders  import place_buy, place_sell, get_fill_price
from config import (
    NIFTY_LOT_SIZE, ACCOUNT_CAPITAL,
    SIGNAL_CHECK_INTERVAL, POSITION_CHECK_INTERVAL,
    ORDER_FILL_WAIT, MAX_TRADES_PER_DAY,
    FORCE_CLOSE_TIME,
)
from risk.sizing import compute_lots
from risk.trail  import TrailState, init_trail, update_trail
from runner.session import is_market_open, is_force_close_time
from signals.engine import generate_signal
from signals.types  import Direction

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State machine types
# ---------------------------------------------------------------------------

class State(Enum):
    IDLE     = auto()
    IN_TRADE = auto()
    DONE     = auto()


@dataclass
class Position:
    symbol:      str
    direction:   str           # "CE" or "PE"
    strike:      int
    expiry:      date
    lots:        int
    qty:         int
    order_id:    str
    entry_price: float = 0.0
    trail:       Optional[TrailState] = None
    opened_at:   datetime = field(default_factory=datetime.now)

    def age_minutes(self) -> float:
        return (datetime.now() - self.opened_at).total_seconds() / 60


# ---------------------------------------------------------------------------
# ATR helper (for dynamic trail width)
# ---------------------------------------------------------------------------

def _current_atr(df, period: int = 14) -> float:
    """ATR(14) of the underlying on the most recent bars."""
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c   = c.shift(1)
    tr = np.maximum.reduce([h - l, (h - prev_c).abs(), (l - prev_c).abs()])
    return float(tr.rolling(period).mean().iloc[-1])


# ---------------------------------------------------------------------------
# Core loop
# ---------------------------------------------------------------------------

def run_session() -> None:
    """
    Run one full intraday trading session.

    Call this after wait_for_market() and verify_broker_connection().
    Returns when FORCE_CLOSE_TIME is reached or MAX_TRADES_PER_DAY is hit.
    """
    state:        State             = State.IDLE
    position:     Optional[Position] = None
    trades_today: int               = 0

    log.info("=== Trading session started ===")

    while True:

        # ── End-of-session gate ──────────────────────────────────────────
        if is_force_close_time() or not is_market_open():
            if state == State.IN_TRADE and position:
                log.info("Force-close time. Closing %s.", position.symbol)
                _close(position, "TIME EXIT (force close)")
            log.info("=== Session ended ===")
            return

        if trades_today >= MAX_TRADES_PER_DAY and state == State.IDLE:
            log.info("Max trades (%d) reached. Waiting for session end.", MAX_TRADES_PER_DAY)
            state = State.DONE

        if state == State.DONE:
            time.sleep(60)
            continue

        # ── IDLE: look for a signal ──────────────────────────────────────
        if state == State.IDLE:
            log.info("[IDLE] Fetching data and evaluating signal …")
            try:
                df     = fetch_fyers_ohlcv()
                signal = generate_signal(df)
                log.info(
                    "Signal → %s  score=%.0f%%  [%s]",
                    signal.direction.value, signal.score * 100, signal.recommendation,
                )

                if signal.direction in (Direction.CE, Direction.PE):
                    direction = signal.direction.value
                    spot      = get_spot()
                    sym, strike, expiry = select_option(spot, direction)

                    ltp  = get_ltp(sym)
                    lots = compute_lots(entry_premium=ltp, capital=ACCOUNT_CAPITAL)
                    qty  = lots * NIFTY_LOT_SIZE

                    log.info(
                        "Entering %s  symbol=%s  lots=%d  qty=%d  ltp=%.2f",
                        direction, sym, lots, qty, ltp,
                    )
                    order_id = place_buy(sym, qty)

                    time.sleep(ORDER_FILL_WAIT)
                    fill = get_fill_price(order_id) or ltp   # fallback to pre-order LTP

                    atr   = _current_atr(df)
                    trail = init_trail(fill, underlying_atr=atr)

                    position = Position(
                        symbol=sym, direction=direction,
                        strike=strike, expiry=expiry,
                        lots=lots, qty=qty, order_id=order_id,
                        entry_price=fill, trail=trail,
                    )
                    trades_today += 1
                    state = State.IN_TRADE
                    log.info(
                        "Position open  fill=%.2f  trail=%.0f%%  stop=%.2f",
                        fill, trail.trail_pct * 100, trail.stop_level,
                    )
                else:
                    log.info("No trade signal. Next check in %ds.", SIGNAL_CHECK_INTERVAL)

            except Exception as exc:
                log.error("Signal/entry error: %s", exc, exc_info=True)

            time.sleep(SIGNAL_CHECK_INTERVAL)

        # ── IN_TRADE: monitor and trail ──────────────────────────────────
        elif state == State.IN_TRADE:
            try:
                ltp = get_ltp(position.symbol)
                update_trail(position.trail, ltp)

                pnl_pct = (ltp - position.entry_price) / position.entry_price * 100
                log.info(
                    "[IN_TRADE] %s  ltp=%.2f  peak=%.2f  stop=%.2f  P&L=%+.1f%%  age=%.0fmin",
                    position.symbol, ltp,
                    position.trail.peak_price,
                    position.trail.stop_level,
                    pnl_pct,
                    position.age_minutes(),
                )

                if position.trail.is_closed:
                    _close(position, position.trail.close_reason)
                    position = None
                    state    = State.IDLE

            except Exception as exc:
                log.error("Trail monitor error: %s", exc, exc_info=True)

            time.sleep(POSITION_CHECK_INTERVAL)


def _close(pos: Position, reason: str) -> None:
    """Place a market sell to close the position."""
    log.info("Closing %s (%d qty).  Reason: %s", pos.symbol, pos.qty, reason)
    try:
        oid = place_sell(pos.symbol, pos.qty)
        log.info("Close order placed: %s", oid)
    except Exception as exc:
        log.error("Close order FAILED: %s — manual intervention required!", exc)

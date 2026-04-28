"""
Dynamic trailing stop on option premium.

Algorithm
---------
At entry
  trail_pct = max(MIN_TRAIL_PCT, ATR_MULTIPLIER * atr_of_underlying / entry_premium)
  peak      = entry_premium
  stop      = peak * (1 - trail_pct)

Each tick
  if current_ltp > peak:
      peak = current_ltp
      stop = peak * (1 - trail_pct)   # ratchet up, never down

Exit conditions (checked in priority order)
  1. TARGET   : ltp >= entry * (1 + TARGET_PCT)           → full profit exit
  2. TRAIL    : ltp <= stop                                → trailing stop hit
  3. MAX_LOSS : ltp <= entry * (1 - MAX_LOSS_PCT)          → hard stop

Why trail on premium rather than underlying?
  For short-dated ITM options delta ≈ 0.6–0.8, so the premium moves
  roughly in proportion to the underlying. Trailing the premium directly
  avoids needing real-time Greeks and works for both CE and PE positions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from config import MIN_TRAIL_PCT, ATR_MULTIPLIER, MAX_LOSS_PCT, TARGET_PCT

log = logging.getLogger(__name__)


@dataclass
class TrailState:
    entry_price:  float
    peak_price:   float = 0.0
    trail_pct:    float = 0.0
    stop_level:   float = 0.0
    is_closed:    bool  = False
    close_reason: str   = ""
    ticks:        int   = 0       # number of updates processed

    def __post_init__(self) -> None:
        self.peak_price = self.entry_price
        self.trail_pct  = MIN_TRAIL_PCT
        self.stop_level = self.entry_price * (1.0 - self.trail_pct)

    @property
    def unrealised_pct(self) -> float:
        return (self.peak_price - self.entry_price) / self.entry_price


def init_trail(entry_price: float, underlying_atr: float | None = None) -> TrailState:
    """
    Initialise a TrailState at the moment of fill.

    Parameters
    ----------
    entry_price    : option premium paid (INR per unit)
    underlying_atr : ATR(14) of NIFTY in index points (optional).
                     When provided, the trail is widened proportionally to
                     current volatility, preventing premature stops in
                     volatile sessions.
    """
    state = TrailState(entry_price=entry_price)

    if underlying_atr and entry_price > 0:
        atr_pct         = ATR_MULTIPLIER * underlying_atr / entry_price
        state.trail_pct = max(MIN_TRAIL_PCT, atr_pct)
        state.stop_level = entry_price * (1.0 - state.trail_pct)

    log.info(
        "Trail initialised  entry=%.2f  trail=%.0f%%  stop=%.2f",
        entry_price, state.trail_pct * 100, state.stop_level,
    )
    return state


def update_trail(state: TrailState, current_ltp: float) -> TrailState:
    """
    Update the trail state with the latest option LTP.

    Mutates *state* in-place and returns it for convenience.
    Call this on every position-monitor tick.
    """
    if state.is_closed:
        return state

    state.ticks += 1

    # Ratchet peak upward only — never let the stop slide down
    if current_ltp > state.peak_price:
        state.peak_price = current_ltp
        state.stop_level = state.peak_price * (1.0 - state.trail_pct)
        log.debug("New peak %.2f  stop ratcheted to %.2f", current_ltp, state.stop_level)

    pnl_pct = (current_ltp - state.entry_price) / state.entry_price * 100

    # --- exit checks -------------------------------------------------------
    if current_ltp >= state.entry_price * (1.0 + TARGET_PCT):
        state.is_closed    = True
        state.close_reason = (
            f"TARGET +{TARGET_PCT:.0%}  ltp={current_ltp:.2f}  "
            f"entry={state.entry_price:.2f}  P&L={pnl_pct:+.1f}%"
        )

    elif current_ltp <= state.stop_level:
        state.is_closed    = True
        state.close_reason = (
            f"TRAIL STOP  ltp={current_ltp:.2f}  stop={state.stop_level:.2f}  "
            f"peak={state.peak_price:.2f}  trail={state.trail_pct:.0%}  P&L={pnl_pct:+.1f}%"
        )

    elif current_ltp <= state.entry_price * (1.0 - MAX_LOSS_PCT):
        state.is_closed    = True
        state.close_reason = (
            f"MAX_LOSS -{MAX_LOSS_PCT:.0%}  ltp={current_ltp:.2f}  "
            f"entry={state.entry_price:.2f}  P&L={pnl_pct:+.1f}%"
        )

    if state.is_closed:
        log.info("Exit triggered: %s", state.close_reason)

    return state

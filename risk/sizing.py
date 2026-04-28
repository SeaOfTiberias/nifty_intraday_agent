"""
Position sizing.

The maximum capital at risk per trade is MAX_RISK_PER_TRADE * ACCOUNT_CAPITAL.
For options we risk the full premium (there's no stop that guarantees we
won't lose more on a gap, but MAX_LOSS_PCT in trail.py limits the drawdown).

  max_risk_amount = ACCOUNT_CAPITAL * MAX_RISK_PER_TRADE
  cost_per_lot    = entry_premium  * NIFTY_LOT_SIZE
  lots            = floor(max_risk_amount / cost_per_lot)   (min 1)
"""

from __future__ import annotations

import logging

from config import ACCOUNT_CAPITAL, MAX_RISK_PER_TRADE, NIFTY_LOT_SIZE

log = logging.getLogger(__name__)


def compute_lots(
    entry_premium: float,
    capital:       float = ACCOUNT_CAPITAL,
    max_risk_pct:  float = MAX_RISK_PER_TRADE,
    lot_size:      int   = NIFTY_LOT_SIZE,
) -> int:
    """
    Return the number of lots to trade.

    Parameters
    ----------
    entry_premium : option LTP at the time of entry (INR per unit)
    capital       : available trading capital (INR)
    max_risk_pct  : fraction of capital willing to risk on this trade
    lot_size      : units per lot (NIFTY = 75 as of 2024)

    Returns
    -------
    int >= 1
    """
    if entry_premium <= 0:
        log.warning("entry_premium=%.2f; defaulting to 1 lot.", entry_premium)
        return 1

    max_risk   = capital * max_risk_pct
    cost_1_lot = entry_premium * lot_size
    lots       = max(1, int(max_risk / cost_1_lot))

    log.info(
        "Sizing: capital=%.0f  risk_pct=%.0f%%  premium=%.2f  "
        "cost/lot=%.0f  → %d lot(s)",
        capital, max_risk_pct * 100, entry_premium, cost_1_lot, lots,
    )
    return lots

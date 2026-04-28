"""
Order placement and status helpers.

All orders are INTRADAY market orders (MIS product type).
Fyers order side: 1 = Buy, -1 = Sell.
Fyers order type: 1 = Limit, 2 = Market, 3 = Stop, 4 = Stop-Limit.
"""

from __future__ import annotations

import time
import logging

from broker.client import get_client, get_ltp

log = logging.getLogger(__name__)


def _build_order(symbol: str, qty: int, side: int) -> dict:
    return {
        "symbol":       symbol,
        "qty":          qty,
        "type":         2,          # Market
        "side":         side,
        "productType":  "INTRADAY",
        "limitPrice":   0,
        "stopPrice":    0,
        "validity":     "DAY",
        "disclosedQty": 0,
        "offlineOrder": False,
    }


def place_buy(symbol: str, qty: int) -> str:
    """Place a market buy. Returns the Fyers order ID."""
    resp = get_client().place_order(data=_build_order(symbol, qty, side=1))
    if resp.get("code") != 200:
        raise RuntimeError(f"BUY order rejected: {resp}")
    order_id = resp["id"]
    log.info("BUY placed  symbol=%s  qty=%d  order_id=%s", symbol, qty, order_id)
    return order_id


def place_sell(symbol: str, qty: int) -> str:
    """Place a market sell to close a long position. Returns the order ID."""
    resp = get_client().place_order(data=_build_order(symbol, qty, side=-1))
    if resp.get("code") != 200:
        raise RuntimeError(f"SELL order rejected: {resp}")
    order_id = resp["id"]
    log.info("SELL placed  symbol=%s  qty=%d  order_id=%s", symbol, qty, order_id)
    return order_id


def get_fill_price(order_id: str, retries: int = 5, delay: float = 2.0) -> float:
    """
    Poll the order book until the order is filled and return the traded price.
    Falls back to 0.0 if the order is still pending after `retries` attempts.
    """
    fyers = get_client()
    for _ in range(retries):
        resp = fyers.orderbook()
        if resp.get("code") == 200:
            for order in resp.get("orderBook", []):
                if str(order.get("id")) == str(order_id):
                    traded = float(order.get("tradedPrice", 0))
                    status = order.get("status")
                    # Fyers status 2 = Filled
                    if status == 2 and traded > 0:
                        return traded
        time.sleep(delay)
    log.warning("Could not confirm fill for order %s after %d retries.", order_id, retries)
    return 0.0

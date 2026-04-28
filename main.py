#!/usr/bin/env python3
"""
NIFTY 50 Options Signal Generator & Automated Trader
-----------------------------------------------------
Two modes:

  analyze  (default)
    Pull historical data from Yahoo Finance, run the four-indicator signal
    engine, and print a CE/PE recommendation.  No broker credentials needed.

  trade
    Authenticate with Fyers, wait for market open, then run the live
    intraday loop: signal → enter ITM option → trail stop → close.

Usage
-----
  python main.py                          # analyze, 5m candles
  python main.py --interval 15m           # 15-minute timeframe
  python main.py analyze --watch          # reprint signal every 5 min

  python main.py trade                    # live trading session (Fyers)
  python main.py trade --dry-run          # simulate without placing orders

DISCLAIMER
----------
This software is for educational and research purposes only.
It does NOT constitute financial advice.  Options trading involves
significant risk of loss.  Test thoroughly in dry-run mode before
committing real capital.
"""

import argparse
import logging
import sys
import time

from signals.types import Direction, TradeSignal

# ---------------------------------------------------------------------------
# Optional rich output
# ---------------------------------------------------------------------------
try:
    from rich.console import Console
    from rich.table   import Table
    from rich.panel   import Panel
    from rich         import box
    _RICH    = True
    _console = Console()
except ImportError:
    _RICH = False


def _dir_color(direction: Direction) -> str:
    return {"CE": "green", "PE": "red", "NEUTRAL": "yellow"}[direction.value]


def display_signal(signal: TradeSignal) -> None:
    if not _RICH:
        print(signal)
        return

    color = _dir_color(signal.direction)
    _console.print()
    _console.rule(f"[bold {color}]NIFTY 50 — Signal Analysis[/bold {color}]")
    _console.print(
        f"[dim]{signal.timestamp}[/dim]  "
        f"NIFTY spot @ [bold]{signal.spot_price:,.2f}[/bold]"
    )
    _console.print(
        f"Signal  : [{color}][bold]{signal.direction.value}[/bold][/{color}]"
        f"  (confidence {signal.score:.0%})"
    )
    _console.print(f"Action  : [bold]{signal.recommendation}[/bold]")
    _console.print()

    table = Table(box=box.SIMPLE_HEAVY, header_style="bold dim")
    table.add_column("Indicator",  style="cyan", width=12)
    table.add_column("Bias",                      width=10)
    table.add_column("Strength", justify="right",  width=9)
    table.add_column("Detail")

    for ind in signal.indicators:
        c     = _dir_color(ind.direction)
        arrow = {"CE": "▲", "PE": "▼", "NEUTRAL": "─"}[ind.direction.value]
        table.add_row(
            ind.name,
            f"[{c}]{arrow} {ind.direction.value}[/{c}]",
            f"{ind.strength:.0%}",
            ind.description,
        )
    _console.print(table)
    _console.rule()
    _console.print()


# ---------------------------------------------------------------------------
# Analyze mode
# ---------------------------------------------------------------------------

def cmd_analyze(args: argparse.Namespace) -> None:
    from data.fetcher   import fetch_ohlcv
    from signals.engine import generate_signal

    def once() -> None:
        if _RICH:
            _console.print(f"[dim]Fetching {args.symbol} {args.interval}/{args.period} …[/dim]")
        else:
            print(f"Fetching {args.symbol} {args.interval}/{args.period} …")
        df     = fetch_ohlcv(args.symbol, args.interval, args.period)
        signal = generate_signal(df)
        display_signal(signal)

    if args.watch:
        while True:
            try:
                once()
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
            print(f"Next refresh in {args.delay}s  (Ctrl+C to stop)")
            time.sleep(args.delay)
    else:
        once()


# ---------------------------------------------------------------------------
# Backtest mode
# ---------------------------------------------------------------------------

def cmd_backtest(args: argparse.Namespace) -> None:
    import logging as _log
    _log.basicConfig(level=_log.WARNING, format="%(levelname)s %(message)s")

    from data.fetcher        import fetch_ohlcv
    from backtest.engine     import run_backtest
    from backtest.report     import print_report

    # yfinance 5m data is capped at 60 days; 15m/1h allow longer periods
    print(f"Fetching {args.symbol} {args.interval} / {args.period} …")
    df = fetch_ohlcv(args.symbol, args.interval, args.period)
    print(f"Downloaded {len(df)} bars  ({df.index[0]}  to  {df.index[-1]})")

    bars_per_day = {"1m": 375, "5m": 75, "15m": 25, "1h": 6, "1d": 1}.get(args.interval, 75)

    trades = run_backtest(
        df,
        capital=args.capital,
        bars_per_day=bars_per_day,
        transaction_cost_per_lot=args.cost,
    )

    print_report(
        trades,
        capital=args.capital,
        period=f"{df.index[0].date()} to {df.index[-1].date()}",
        interval=args.interval,
        chart_dir=args.chart_dir if args.charts else None,
    )


# ---------------------------------------------------------------------------
# Trade mode
# ---------------------------------------------------------------------------

def cmd_trade(args: argparse.Namespace) -> None:
    from runner.session import wait_for_market, verify_broker_connection
    from runner.loop    import run_session

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("trading.log"),
        ],
    )
    log = logging.getLogger(__name__)

    if args.dry_run:
        log.info("DRY-RUN mode — orders will be logged but NOT submitted to Fyers.")
        _patch_dry_run()

    log.info("Starting NIFTY options trading agent.")

    # Authenticate and verify connection before waiting for market
    spot = verify_broker_connection()
    log.info("NIFTY spot: %.2f", spot)

    wait_for_market()
    run_session()


def _patch_dry_run() -> None:
    """Replace order functions with no-ops that log instead of submitting."""
    import broker.orders as _ord

    def _fake_buy(symbol, qty):
        logging.getLogger("broker.orders").info(
            "[DRY-RUN] BUY  %s  qty=%d", symbol, qty
        )
        return "DRY-RUN-BUY"

    def _fake_sell(symbol, qty):
        logging.getLogger("broker.orders").info(
            "[DRY-RUN] SELL %s  qty=%d", symbol, qty
        )
        return "DRY-RUN-SELL"

    def _fake_fill(order_id, **_):
        return 100.0   # fake ₹100 premium

    _ord.place_buy       = _fake_buy
    _ord.place_sell      = _fake_sell
    _ord.get_fill_price  = _fake_fill


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="NIFTY 50 CE/PE signal generator and automated trader",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = p.add_subparsers(dest="mode")

    # -- analyze sub-command (also the default) ----------------------------
    a = sub.add_parser("analyze", help="Print signal from Yahoo Finance data")
    a.add_argument("--symbol",   default="^NSEI")
    a.add_argument("--interval", default="5m",  help="1m 5m 15m 1h 1d")
    a.add_argument("--period",   default="5d",  help="1d 5d 1mo …")
    a.add_argument("--watch",    action="store_true")
    a.add_argument("--delay",    type=int, default=300)

    # -- backtest sub-command ----------------------------------------------
    b = sub.add_parser("backtest", help="Walk-forward backtest using Yahoo Finance data")
    b.add_argument("--symbol",    default="^NSEI",  help="Yahoo Finance ticker")
    b.add_argument("--interval",  default="5m",     help="Candle interval (5m / 15m / 1h)")
    b.add_argument("--period",    default="60d",
                   help="History window — note: yfinance caps 5m at 60d, use 1h for longer")
    b.add_argument("--capital",   type=float, default=500_000, help="Simulated capital (₹)")
    b.add_argument("--cost",      type=float, default=75.0,
                   help="Transaction cost per lot per side (₹) — brokerage + STT estimate")
    b.add_argument("--charts",    action="store_true", help="Save performance charts (needs matplotlib)")
    b.add_argument("--chart-dir", default="charts",   help="Directory for chart output")

    # -- trade sub-command -------------------------------------------------
    t = sub.add_parser("trade", help="Live Fyers trading session")
    t.add_argument(
        "--dry-run", action="store_true",
        help="Simulate trades — no real orders sent to Fyers",
    )

    # Top-level analyze flags (so 'python main.py' works without subcommand)
    p.add_argument("--symbol",   default="^NSEI")
    p.add_argument("--interval", default="5m")
    p.add_argument("--period",   default="5d")
    p.add_argument("--watch",    action="store_true")
    p.add_argument("--delay",    type=int, default=300)

    return p


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    if args.mode == "backtest":
        cmd_backtest(args)
    elif args.mode == "trade":
        cmd_trade(args)
    else:
        cmd_analyze(args)


if __name__ == "__main__":
    main()

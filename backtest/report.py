"""
Backtest performance report.

Prints a rich console table (or plain text fallback).
Optionally saves charts to a directory using matplotlib.
"""

from __future__ import annotations

import os
import logging
from dataclasses import asdict
from typing import Sequence

import numpy as np
import pandas as pd

from backtest.engine import Trade

log = logging.getLogger(__name__)

import sys as _sys
try:
    from rich.console import Console
    from rich.table   import Table
    from rich.panel   import Panel
    from rich         import box as rbox
    # Rich legacy Windows renderer doesn't support Unicode box chars — use plain text
    _RICH = _sys.stdout.encoding is not None and _sys.stdout.encoding.lower() in ("utf-8", "utf-16")
    _con  = Console(highlight=False) if _RICH else None
except ImportError:
    _RICH = False
    _con  = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    _MPL = True
except ImportError:
    _MPL = False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(trades: Sequence[Trade], capital: float = 500_000) -> dict:
    if not trades:
        return {}

    df = pd.DataFrame([asdict(t) for t in trades])

    wins   = df[df["net_pnl"] > 0]
    losses = df[df["net_pnl"] <= 0]

    gross_profit = float(wins["net_pnl"].sum())   if len(wins)   else 0.0
    gross_loss   = abs(float(losses["net_pnl"].sum())) if len(losses) else 0.0

    cum  = df["net_pnl"].cumsum()
    peak = cum.cummax()
    dd   = cum - peak

    # Daily Sharpe
    df["entry_date"] = df["entry_time"].str[:10]
    daily  = df.groupby("entry_date")["net_pnl"].sum()
    sharpe = (daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0

    # Direction breakdown
    ce = df[df["direction"] == "CE"]
    pe = df[df["direction"] == "PE"]

    # Exit-reason breakdown (first word of reason string)
    reasons = df["close_reason"].str.split().str[0].value_counts().to_dict()

    return {
        # Trade count
        "total_trades": len(df),
        "winners":      len(wins),
        "losers":       len(losses),
        "win_rate":     len(wins) / len(df),
        # Per-trade P&L
        "avg_win":      float(wins["net_pnl"].mean())   if len(wins)   else 0.0,
        "avg_loss":     float(losses["net_pnl"].mean()) if len(losses) else 0.0,
        "largest_win":  float(df["net_pnl"].max()),
        "largest_loss": float(df["net_pnl"].min()),
        # Session P&L
        "gross_profit":    gross_profit,
        "gross_loss":      gross_loss,
        "profit_factor":   gross_profit / gross_loss if gross_loss else float("inf"),
        "total_gross_pnl": float(df["gross_pnl"].sum()),
        "total_costs":     float(df["costs"].sum()),
        "total_net_pnl":   float(df["net_pnl"].sum()),
        "return_pct":      float(df["net_pnl"].sum()) / capital,
        # Risk
        "max_drawdown":    float(dd.min()),
        "max_dd_pct":      float(dd.min()) / capital,
        "sharpe":          float(sharpe),
        # Direction split
        "ce_trades": len(ce),
        "ce_wins":   int((ce["net_pnl"] > 0).sum()),
        "ce_pnl":    float(ce["net_pnl"].sum()),
        "pe_trades": len(pe),
        "pe_wins":   int((pe["net_pnl"] > 0).sum()),
        "pe_pnl":    float(pe["net_pnl"].sum()),
        # Duration
        "avg_duration_bars":    float(df["duration_bars"].mean()),
        "median_duration_bars": float(df["duration_bars"].median()),
        # Exit breakdown
        "exit_reasons": reasons,
    }


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def _fmt_inr(v: float) -> str:
    sign = "+" if v > 0 else ""
    return f"{sign}Rs.{v:,.0f}"


def _pct(v: float) -> str:
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.1%}"


def print_report(
    trades:    Sequence[Trade],
    capital:   float = 500_000,
    period:    str   = "",
    interval:  str   = "5m",
    chart_dir: str | None = None,
) -> None:
    m = compute_metrics(trades, capital)

    if not m:
        print("No trades generated — check MIN_SIGNAL_SCORE or widen the period.")
        return

    # ── Rich output ────────────────────────────────────────────────────────
    if _RICH:
        _rich_report(m, trades, capital, period, interval)
    else:
        _plain_report(m, trades, capital, period, interval)

    # ── Charts ─────────────────────────────────────────────────────────────
    if chart_dir:
        if _MPL:
            _save_charts(trades, m, capital, chart_dir)
        else:
            print("matplotlib not installed — skipping charts. pip install matplotlib")


def _rich_report(m: dict, trades: Sequence[Trade], capital: float, period: str, interval: str) -> None:
    pnl_color = "green" if m["total_net_pnl"] >= 0 else "red"

    _con.print()
    _con.rule("[bold cyan]BACKTEST REPORT[/bold cyan]")
    if period:
        _con.print(f"[dim]Period: {period}   Interval: {interval}   Capital: Rs.{capital:,.0f}[/dim]")
    _con.print()

    # Summary panel
    summary = (
        f"Total Trades : [bold]{m['total_trades']}[/bold]\n"
        f"Winners      : [green]{m['winners']}[/green]  "
        f"({m['win_rate']:.1%})    "
        f"Losers: [red]{m['losers']}[/red]\n"
        f"Profit Factor: [bold]{m['profit_factor']:.2f}[/bold]    "
        f"Sharpe: [bold]{m['sharpe']:.2f}[/bold]\n\n"
        f"Net P&L      : [{pnl_color}][bold]{_fmt_inr(m['total_net_pnl'])}[/bold][/{pnl_color}]"
        f"  ({_pct(m['return_pct'])} on capital)\n"
        f"Max Drawdown : [red]{_fmt_inr(m['max_drawdown'])}[/red]"
        f"  ({_pct(m['max_dd_pct'])})"
    )
    _con.print(Panel(summary, title="Overview", border_style="cyan"))

    # Per-trade metrics table
    t1 = Table(box=rbox.SIMPLE_HEAVY, header_style="bold dim", title="Per-Trade Metrics")
    t1.add_column("Metric",  style="cyan")
    t1.add_column("Value",   justify="right")
    rows = [
        ("Avg Win",           _fmt_inr(m["avg_win"])),
        ("Avg Loss",          _fmt_inr(m["avg_loss"])),
        ("Largest Win",       _fmt_inr(m["largest_win"])),
        ("Largest Loss",      _fmt_inr(m["largest_loss"])),
        ("Avg Duration",      f"{m['avg_duration_bars']:.0f} bars"),
        ("Median Duration",   f"{m['median_duration_bars']:.0f} bars"),
        ("Total Costs (Rs.)",   _fmt_inr(m["total_costs"])),
    ]
    for r in rows:
        t1.add_row(*r)
    _con.print(t1)

    # Direction split
    t2 = Table(box=rbox.SIMPLE_HEAVY, header_style="bold dim", title="CE vs PE")
    t2.add_column("Side",   style="cyan", width=6)
    t2.add_column("Trades", justify="right")
    t2.add_column("Wins",   justify="right")
    t2.add_column("Win %",  justify="right")
    t2.add_column("Net P&L",justify="right")

    for side in ("CE", "PE"):
        nt  = m[f"{side.lower()}_trades"]
        nw  = m[f"{side.lower()}_wins"]
        pnl = m[f"{side.lower()}_pnl"]
        c   = "green" if pnl >= 0 else "red"
        t2.add_row(
            f"[bold]{side}[/bold]",
            str(nt),
            str(nw),
            f"{nw/nt:.1%}" if nt else "—",
            f"[{c}]{_fmt_inr(pnl)}[/{c}]",
        )
    _con.print(t2)

    # Exit reasons
    t3 = Table(box=rbox.SIMPLE_HEAVY, header_style="bold dim", title="Exit Reasons")
    t3.add_column("Reason", style="cyan")
    t3.add_column("Count",  justify="right")
    for reason, cnt in sorted(m["exit_reasons"].items(), key=lambda x: -x[1]):
        t3.add_row(reason, str(cnt))
    _con.print(t3)

    # Top 5 wins / losses
    df = pd.DataFrame([asdict(t) for t in trades])
    _con.print()
    _con.print("[bold]Top 5 Wins[/bold]")
    _print_trade_table(_con, df.nlargest(5, "net_pnl"))
    _con.print("[bold]Top 5 Losses[/bold]")
    _print_trade_table(_con, df.nsmallest(5, "net_pnl"))
    _con.rule()


def _print_trade_table(con, subset: pd.DataFrame) -> None:
    t = Table(box=rbox.MINIMAL, show_header=True, header_style="dim")
    t.add_column("Date",      style="dim",   width=20)
    t.add_column("Dir",                      width=4)
    t.add_column("Strike",    justify="right", width=7)
    t.add_column("Entry Rs.",   justify="right", width=8)
    t.add_column("Exit Rs.",    justify="right", width=8)
    t.add_column("Net P&L",   justify="right", width=12)
    t.add_column("Reason",    width=22)

    for _, row in subset.iterrows():
        c   = "green" if row["net_pnl"] > 0 else "red"
        t.add_row(
            str(row["entry_time"])[:19],
            row["direction"],
            str(row["strike"]),
            f"{row['entry_premium']:.1f}",
            f"{row['exit_premium']:.1f}",
            f"[{c}]{_fmt_inr(row['net_pnl'])}[/{c}]",
            str(row["close_reason"])[:22],
        )
    con.print(t)


def _plain_report(m: dict, trades: Sequence[Trade], capital: float, period: str, interval: str) -> None:
    sep = "=" * 60
    print(sep)
    print("  BACKTEST REPORT")
    if period:
        print(f"  Period: {period}  Interval: {interval}  Capital: Rs.{capital:,.0f}")
    print(sep)
    print(f"  Total Trades  : {m['total_trades']}")
    print(f"  Win Rate      : {m['win_rate']:.1%}  ({m['winners']}W / {m['losers']}L)")
    print(f"  Profit Factor : {m['profit_factor']:.2f}")
    print(f"  Sharpe        : {m['sharpe']:.2f}")
    print("-" * 60)
    print(f"  Total Net P&L : {_fmt_inr(m['total_net_pnl'])}  ({_pct(m['return_pct'])})")
    print(f"  Max Drawdown  : {_fmt_inr(m['max_drawdown'])}  ({_pct(m['max_dd_pct'])})")
    print(f"  Avg Win       : {_fmt_inr(m['avg_win'])}")
    print(f"  Avg Loss      : {_fmt_inr(m['avg_loss'])}")
    print("-" * 60)
    print(f"  CE -> {m['ce_trades']} trades  {m['ce_wins']}W  {_fmt_inr(m['ce_pnl'])}")
    print(f"  PE -> {m['pe_trades']} trades  {m['pe_wins']}W  {_fmt_inr(m['pe_pnl'])}")
    print(sep)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _save_charts(trades: Sequence[Trade], m: dict, capital: float, chart_dir: str) -> None:
    os.makedirs(chart_dir, exist_ok=True)
    df = pd.DataFrame([asdict(t) for t in trades])
    df["entry_dt"] = pd.to_datetime(df["entry_time"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Backtest Results — NIFTY Options Signal Strategy", fontsize=14, fontweight="bold")

    # 1. Cumulative P&L
    ax = axes[0, 0]
    cum = df["net_pnl"].cumsum()
    ax.plot(range(len(cum)), cum.values, color="steelblue", linewidth=1.5)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.fill_between(range(len(cum)), 0, cum.values,
                    where=cum.values >= 0, alpha=0.15, color="green")
    ax.fill_between(range(len(cum)), 0, cum.values,
                    where=cum.values < 0, alpha=0.15, color="red")
    ax.set_title("Cumulative Net P&L (Rs.)")
    ax.set_xlabel("Trade #")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rs.{x:,.0f}"))

    # 2. Drawdown
    ax = axes[0, 1]
    peak = cum.cummax()
    dd   = cum - peak
    ax.fill_between(range(len(dd)), dd.values, 0, color="crimson", alpha=0.5)
    ax.set_title("Drawdown (Rs.)")
    ax.set_xlabel("Trade #")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"Rs.{x:,.0f}"))

    # 3. P&L distribution
    ax = axes[1, 0]
    wins_  = df[df["net_pnl"] > 0]["net_pnl"]
    losses_= df[df["net_pnl"] <= 0]["net_pnl"]
    ax.hist(wins_.values,   bins=20, color="seagreen", alpha=0.7, label="Wins")
    ax.hist(losses_.values, bins=20, color="crimson",  alpha=0.7, label="Losses")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Trade P&L Distribution (Rs.)")
    ax.set_xlabel("Net P&L per trade")
    ax.legend()

    # 4. CE vs PE P&L bars
    ax = axes[1, 1]
    sides = ["CE", "PE"]
    pnls  = [m["ce_pnl"], m["pe_pnl"]]
    colors= ["seagreen" if p >= 0 else "crimson" for p in pnls]
    bars  = ax.bar(sides, pnls, color=colors, alpha=0.8, width=0.4)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title("Net P&L by Direction (Rs.)")
    for bar, val in zip(bars, pnls):
        ax.text(bar.get_x() + bar.get_width() / 2, val,
                f"Rs.{val:,.0f}", ha="center",
                va="bottom" if val >= 0 else "top", fontsize=9)

    plt.tight_layout()
    out = os.path.join(chart_dir, "backtest_charts.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Charts saved -> {out}")

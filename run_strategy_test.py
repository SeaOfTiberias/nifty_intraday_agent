"""
NIFTY Regime-Momentum Options Strategy — comparison backtest.
Runs two variants side-by-side and prints a diff table.

  V1 (baseline) : trail=18%, trail activates immediately
  V2 (improved) : trail=25%, trail only activates after MIN_HOLD_BARS (2h)

Run: python run_strategy_test.py
"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, yfinance as yf
from dataclasses import dataclass
from datetime import date

sys.path.insert(0, ".")
from indicators import ema, compute_macd, cci_with_ma, rsi_with_ma
from backtest.pricing import bs_price, years_to_expiry, rolling_vol_series
from risk.trail import init_trail, update_trail
from risk.sizing import compute_lots
from config import (
    NIFTY_STRIKE_STEP, CE_STRIKE_OFFSET, PE_STRIKE_OFFSET,
    NIFTY_LOT_SIZE, ACCOUNT_CAPITAL, CROSSOVER_LOOKBACK, SIGNAL_WEIGHTS,
)

# ── Fixed parameters (same for both variants) ────────────────────────────
SIGNAL_THRESHOLD = 0.60
ENTRY_CLOSE_HOUR = 13       # no new entries at or after 13:00 IST
HARD_CLOSE_HOUR  = 14       # force-close all positions by 14:00 IST
MAX_TRADES_DAY   = 1
COST_PER_LOT     = 100.0    # Rs. per lot per side (brokerage + STT)
RFR              = 0.065
BARS_PER_DAY_1H  = 6
WARMUP           = 100


@dataclass
class Trade:
    direction:   str
    entry_price: float
    exit_price:  float
    entry_time:  str
    exit_time:   str
    lots:        int
    gross_pnl:   float
    costs:       float
    net_pnl:     float
    reason:      str
    bars_held:   int
    regime:      str


# ── Indicator helpers ─────────────────────────────────────────────────────

def _atm(spot):
    return round(spot / NIFTY_STRIKE_STEP) * NIFTY_STRIKE_STEP


def _strike(spot, d):
    return _atm(spot) + (CE_STRIKE_OFFSET if d == "CE" else PE_STRIKE_OFFSET)


def _crossover(fast, slow, i, lb=CROSSOVER_LOOKBACK):
    for k in range(1, lb + 1):
        ci, pi = i - k + 1, i - k
        if pi < 0:
            break
        vals = [fast.iloc[ci], fast.iloc[pi], slow.iloc[ci], slow.iloc[pi]]
        if any(pd.isna(vals)):
            break
        if vals[0] > vals[2] and vals[1] <= vals[3]:
            return 1
        if vals[0] < vals[2] and vals[1] >= vals[3]:
            return -1
    return 0


def _score(i, ef, es, ml, sl_s, hist, cv, cma, rv, rma):
    ce = _crossover(ef, es, i); bull_e = ef.iloc[i] > es.iloc[i]
    if   ce ==  1: ed, es_ = "CE", 1.00
    elif ce == -1: ed, es_ = "PE", 1.00
    elif bull_e:   ed, es_ = "CE", 0.55
    else:          ed, es_ = "PE", 0.55

    cm = _crossover(ml, sl_s, i); bull_m = ml.iloc[i] > sl_s.iloc[i]
    hu = hist.iloc[i] > hist.iloc[i - 1] if i > 0 else False
    if   cm ==  1:               md, ms = "CE", 1.00
    elif cm == -1:               md, ms = "PE", 1.00
    elif bull_m and hu:          md, ms = "CE", 0.75
    elif bull_m:                 md, ms = "CE", 0.45
    elif not bull_m and not hu:  md, ms = "PE", 0.75
    else:                        md, ms = "PE", 0.45

    cc = _crossover(cv, cma, i); cval = float(cv.iloc[i]); bull_c = cval > float(cma.iloc[i])
    if   cc ==  1:               cd, cs = "CE", 1.00
    elif cc == -1:               cd, cs = "PE", 1.00
    elif bull_c and cval > 100:  cd, cs = "CE", 0.85
    elif bull_c:                 cd, cs = "CE", 0.55
    elif not bull_c and cval < -100: cd, cs = "PE", 0.85
    else:                        cd, cs = "PE", 0.55

    cr = _crossover(rv, rma, i); rval = float(rv.iloc[i]); bull_r = rval > float(rma.iloc[i])
    if   cr ==  1:               rd, rs = "CE", 1.00
    elif cr == -1:               rd, rs = "PE", 1.00
    elif bull_r and rval < 70:   rd, rs = "CE", 0.80
    elif bull_r:                 rd, rs = "CE", 0.40
    elif not bull_r and rval > 30: rd, rs = "PE", 0.80
    else:                        rd, rs = "PE", 0.40

    rows = [(ed,es_,SIGNAL_WEIGHTS["ema_cross"]),(md,ms,SIGNAL_WEIGHTS["macd"]),
            (cd,cs,SIGNAL_WEIGHTS["cci"]),       (rd,rs,SIGNAL_WEIGHTS["rsi"])]
    c = sum(w*s for d,s,w in rows if d=="CE")
    p = sum(w*s for d,s,w in rows if d=="PE")
    return c, p


def get_regime(day, dd):
    prev = dd[dd.index.date < day]
    if len(prev) < 52:
        return "NEUTRAL"
    row = prev.iloc[-1]
    c, m50, slp = float(row["Close"]), float(row["ma50"]), float(row["ma50_slope"])
    if c < m50 and slp < 0:
        return "PE"
    if c > m50 and slp > 0:
        return "CE"
    return "NEUTRAL"


# ── Core simulation ───────────────────────────────────────────────────────

def run(label, trail_pct, min_hold_bars, df, dd,
        ef, es, ml, sl_s, hist, cv, cma, rv, rma, vol_s, atr_s):
    """
    Walk-forward simulation.

    min_hold_bars : number of 1h bars to hold before the trail stop can fire.
                    During this window only the hard stop (-30%) applies.
    """
    trades = []
    pos = None
    trail_st = None
    bars_in_pos = 0
    today_str = ""
    today_count = 0

    for i in range(WARMUP, len(df)):
        ts   = df.index[i]
        spot = float(df["Close"].iloc[i])
        day  = ts.date()
        hour = ts.hour

        if str(day) != today_str:
            today_str   = str(day)
            today_count = 0

        sigma = float(vol_s.iloc[i]) if not np.isnan(vol_s.iloc[i]) else 0.18
        T     = years_to_expiry(day)

        # ── Force-close at hard_close hour ───────────────────────────────
        if pos and hour >= HARD_CLOSE_HOUR:
            prem  = bs_price(spot, pos["K"], T, sigma, RFR, pos["dir"])
            lots  = pos["lots"]
            gross = (prem - pos["entry_p"]) * lots * NIFTY_LOT_SIZE
            costs = COST_PER_LOT * lots * 2
            trades.append(Trade(
                pos["dir"], pos["entry_p"], prem,
                pos["entry_t"], str(ts), lots,
                gross, costs, gross - costs, "TIME", bars_in_pos, pos["regime"]
            ))
            pos = None; trail_st = None; bars_in_pos = 0
            continue

        # ── Monitor open position ─────────────────────────────────────────
        if pos:
            bars_in_pos += 1
            prem = bs_price(spot, pos["K"], T, sigma, RFR, pos["dir"])

            # Hard stop always active (30% drop from entry)
            hard_stop_hit = prem <= pos["entry_p"] * 0.70

            # Trail stop only fires after min_hold_bars
            trail_active = bars_in_pos >= min_hold_bars
            if trail_active:
                update_trail(trail_st, prem)
                trail_fired = trail_st.is_closed
            else:
                trail_fired = False

            if hard_stop_hit or trail_fired:
                reason = "HARD-STOP" if hard_stop_hit else trail_st.close_reason.split()[0]
                lots   = pos["lots"]
                gross  = (prem - pos["entry_p"]) * lots * NIFTY_LOT_SIZE
                costs  = COST_PER_LOT * lots * 2
                trades.append(Trade(
                    pos["dir"], pos["entry_p"], prem,
                    pos["entry_t"], str(ts), lots,
                    gross, costs, gross - costs, reason, bars_in_pos, pos["regime"]
                ))
                pos = None; trail_st = None; bars_in_pos = 0
            continue

        # ── Entry checks ─────────────────────────────────────────────────
        if hour >= ENTRY_CLOSE_HOUR or today_count >= MAX_TRADES_DAY:
            continue
        if pd.isna([ef.iloc[i], es.iloc[i], ml.iloc[i], cv.iloc[i], rv.iloc[i]]).any():
            continue

        regime = get_regime(day, dd)
        if regime == "NEUTRAL":
            continue

        ce_sc, pe_sc = _score(i, ef, es, ml, sl_s, hist, cv, cma, rv, rma)

        direction = None
        if regime == "CE" and ce_sc >= SIGNAL_THRESHOLD and ce_sc > pe_sc:
            direction = "CE"
        elif regime == "PE" and pe_sc >= SIGNAL_THRESHOLD and pe_sc > ce_sc:
            direction = "PE"

        if direction:
            K        = _strike(spot, direction)
            entry_p  = bs_price(spot, K, T, sigma, RFR, direction)
            lots     = compute_lots(entry_p, ACCOUNT_CAPITAL, lot_size=NIFTY_LOT_SIZE)
            atr_val  = float(atr_s.iloc[i]) if not np.isnan(atr_s.iloc[i]) else None

            trail_st = init_trail(entry_p, underlying_atr=atr_val)
            trail_st.trail_pct  = trail_pct
            trail_st.stop_level = entry_p * (1 - trail_pct)

            pos = {"dir": direction, "K": K, "entry_p": entry_p,
                   "lots": lots, "entry_t": str(ts), "regime": regime}
            bars_in_pos = 0
            today_count += 1

    # Close any position still open at end of data
    if pos:
        i    = len(df) - 1
        spot = float(df["Close"].iloc[i])
        sigma = float(vol_s.iloc[i]) if not np.isnan(vol_s.iloc[i]) else 0.18
        T    = years_to_expiry(df.index[i].date())
        prem = bs_price(spot, pos["K"], T, sigma, RFR, pos["dir"])
        lots = pos["lots"]
        gross = (prem - pos["entry_p"]) * lots * NIFTY_LOT_SIZE
        costs = COST_PER_LOT * lots * 2
        trades.append(Trade(
            pos["dir"], pos["entry_p"], prem,
            pos["entry_t"], str(df.index[i]), lots,
            gross, costs, gross - costs, "END", bars_in_pos, pos["regime"]
        ))

    return pd.DataFrame([t.__dict__ for t in trades])


# ── Metrics helper ────────────────────────────────────────────────────────

def metrics(df_t, capital=ACCOUNT_CAPITAL):
    if df_t.empty:
        return {}
    wins   = df_t[df_t["net_pnl"] > 0]
    losses = df_t[df_t["net_pnl"] <= 0]
    cum    = df_t["net_pnl"].cumsum()
    dd_s   = cum - cum.cummax()
    gp = wins["net_pnl"].sum() if len(wins) else 0
    gl = abs(losses["net_pnl"].sum()) if len(losses) else 0
    dp = df_t.groupby(df_t["entry_time"].str[:10])["net_pnl"].sum()
    sh = dp.mean() / dp.std() * np.sqrt(252) if dp.std() > 0 else 0
    return {
        "n":          len(df_t),
        "wins":       len(wins),
        "losses":     len(losses),
        "wr":         len(wins) / len(df_t),
        "avg_win":    wins["net_pnl"].mean() if len(wins) else 0,
        "avg_loss":   losses["net_pnl"].mean() if len(losses) else 0,
        "wl_ratio":   wins["net_pnl"].mean() / abs(losses["net_pnl"].mean()) if len(wins) and len(losses) else 0,
        "pf":         gp / gl if gl else float("inf"),
        "largest_win":  df_t["net_pnl"].max(),
        "largest_loss": df_t["net_pnl"].min(),
        "total_pnl":  df_t["net_pnl"].sum(),
        "ret_pct":    df_t["net_pnl"].sum() / capital,
        "max_dd":     dd_s.min(),
        "max_dd_pct": dd_s.min() / capital,
        "sharpe":     sh,
        "avg_bars":   df_t["bars_held"].mean(),
        "exits":      df_t["reason"].value_counts().to_dict(),
        "monthly":    df_t.groupby(df_t["entry_time"].str[:7]).agg(
                          trades=("net_pnl","count"),
                          pnl=("net_pnl","sum"),
                          wins=("net_pnl", lambda x:(x>0).sum())
                      ).reset_index(),
    }


# ── Main ─────────────────────────────────────────────────────────────────

print("Downloading data (one fetch, shared by both variants) ...")
raw_1h = yf.download("^NSEI", period="2y", interval="1h", progress=False, auto_adjust=True)
raw_1d = yf.download("^NSEI", period="2y", interval="1d", progress=False, auto_adjust=True)

def flatten(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

df = flatten(raw_1h)
dd = flatten(raw_1d)
dd["ma50"]       = dd["Close"].rolling(50).mean()
dd["ma50_slope"] = dd["ma50"].diff(5)

print(f"1h bars: {len(df)}  |  Daily bars: {len(dd)}")
print("Precomputing indicators ...")

ef  = ema(df["Close"], 5)
es  = ema(df["Close"], 20)
ml, sl_s, hist = compute_macd(df["Close"], 12, 26, 9)
cv, cma = cci_with_ma(df["High"], df["Low"], df["Close"], 34, 52)
rv, rma = rsi_with_ma(df["Close"], 14, 21)
vol_s   = rolling_vol_series(df["Close"], 20, BARS_PER_DAY_1H)
tr_s    = pd.concat([
    df["High"] - df["Low"],
    (df["High"] - df["Close"].shift(1)).abs(),
    (df["Low"]  - df["Close"].shift(1)).abs(),
], axis=1).max(axis=1)
atr_s = tr_s.rolling(14).mean()

ind_args = (ef, es, ml, sl_s, hist, cv, cma, rv, rma, vol_s, atr_s)

print("Running V1 (trail=18%, no min hold) ...")
t1 = run("V1", 0.18, 0, df, dd, *ind_args)
m1 = metrics(t1)

print("Running V2 (trail=25%, min hold=2 bars) ...")
t2 = run("V2", 0.25, 2, df, dd, *ind_args)
m2 = metrics(t2)

# ── Print comparison ──────────────────────────────────────────────────────

def fmt_inr(v): return f"Rs.{v:>+10,.0f}"
def fmt_pct(v): return f"{v:>+7.1%}"
def delta(a, b, is_pct=False):
    d = b - a
    if is_pct: return f"  [{'+' if d>=0 else ''}{d:.1%}]"
    return f"  [{'+' if d>=0 else ''}{d:,.0f}]"

print("\n" + "=" * 70)
print("  STRATEGY COMPARISON — 2-YEAR BACKTEST (Apr 2024 – Apr 2026)")
print(f"  {'Metric':<28} {'V1: 18% trail':>16} {'V2: 25% + 2h hold':>18}")
print("=" * 70)

rows = [
    ("Total trades",         m1["n"],          m2["n"],          False),
    ("Win rate",             m1["wr"],          m2["wr"],         True),
    ("Win / Loss ratio",     m1["wl_ratio"],    m2["wl_ratio"],   False),
    ("Profit factor",        m1["pf"],          m2["pf"],         False),
    ("Avg win (Rs.)",        m1["avg_win"],      m2["avg_win"],    False),
    ("Avg loss (Rs.)",       m1["avg_loss"],     m2["avg_loss"],   False),
    ("Largest win (Rs.)",    m1["largest_win"],  m2["largest_win"],False),
    ("Largest loss (Rs.)",   m1["largest_loss"], m2["largest_loss"],False),
    ("Total net P&L (Rs.)",  m1["total_pnl"],    m2["total_pnl"], False),
    ("Return %",             m1["ret_pct"],      m2["ret_pct"],   True),
    ("Max drawdown (Rs.)",   m1["max_dd"],       m2["max_dd"],    False),
    ("Max drawdown %",       m1["max_dd_pct"],   m2["max_dd_pct"],True),
    ("Sharpe ratio",         m1["sharpe"],       m2["sharpe"],    False),
    ("Avg hold (bars)",      m1["avg_bars"],     m2["avg_bars"],  False),
]

for label, v1, v2, is_pct in rows:
    if is_pct:
        s1 = f"{v1:>+7.1%}"
        s2 = f"{v2:>+7.1%}"
        d  = f"  [{v2-v1:+.1%}]"
    else:
        s1 = f"{v1:>+12,.2f}"
        s2 = f"{v2:>+12,.2f}"
        d  = f"  [{v2-v1:+,.2f}]"
    print(f"  {label:<28} {s1:>16} {s2:>18}  {d}")

print("-" * 70)
print("\n  Exit reason breakdown:")
all_reasons = sorted(set(list(m1["exits"].keys()) + list(m2["exits"].keys())))
for r in all_reasons:
    c1 = m1["exits"].get(r, 0)
    c2 = m2["exits"].get(r, 0)
    print(f"    {r:<14}  V1: {c1:3d}   V2: {c2:3d}   diff: {c2-c1:+d}")

print("\n" + "=" * 70)
print("  MONTHLY P&L — V1 vs V2")
print("=" * 70)

m1_mo = m1["monthly"].set_index("entry_time")
m2_mo = m2["monthly"].set_index("entry_time")
all_months = sorted(set(list(m1_mo.index) + list(m2_mo.index)))

for mo in all_months:
    r1 = m1_mo.loc[mo] if mo in m1_mo.index else None
    r2 = m2_mo.loc[mo] if mo in m2_mo.index else None
    p1 = float(r1["pnl"]) if r1 is not None else 0
    p2 = float(r2["pnl"]) if r2 is not None else 0
    n1 = int(r1["trades"]) if r1 is not None else 0
    n2 = int(r2["trades"]) if r2 is not None else 0
    w1 = int(r1["wins"])   if r1 is not None else 0
    w2 = int(r2["wins"])   if r2 is not None else 0
    diff = p2 - p1
    bar = ("+" * min(int(abs(diff)/4000), 12) if diff >= 0 else "-" * min(int(abs(diff)/4000), 12))
    print(f"  {mo}  V1: {n1:2d}t {w1}W Rs.{p1:>+9,.0f}  |  "
          f"V2: {n2:2d}t {w2}W Rs.{p2:>+9,.0f}  diff: Rs.{diff:>+9,.0f}  {bar}")

print("=" * 70)
print(f"\n  SUMMARY: Net P&L improvement V2 vs V1: Rs.{m2['total_pnl']-m1['total_pnl']:+,.0f}")
print(f"  Sharpe improvement : {m2['sharpe']-m1['sharpe']:+.2f}")
print(f"  Drawdown change    : Rs.{m2['max_dd']-m1['max_dd']:+,.0f}")
print("=" * 70)

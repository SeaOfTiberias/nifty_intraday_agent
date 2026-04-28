"""
Central configuration.
Sensitive values (APP_ID, SECRET) are read from environment / .env file.
Run:  cp .env.example .env  and fill in your credentials.
"""
import os
from datetime import time as dtime

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass   # python-dotenv optional; set env vars directly if not installed

# ==========================================================================
# Signal analysis (yfinance / Fyers history)
# ==========================================================================
NIFTY_YF_SYMBOL  = "^NSEI"        # Yahoo Finance symbol for analysis-only mode
NIFTY_FY_SYMBOL  = "NSE:NIFTY50-INDEX"  # Fyers symbol for live data
DEFAULT_INTERVAL = "5m"
DEFAULT_PERIOD   = "5d"

# --- EMA crossover --------------------------------------------------------
EMA_FAST = 5
EMA_SLOW = 40

# --- MACD -----------------------------------------------------------------
MACD_FAST   = 12
MACD_SLOW   = 26
MACD_SIGNAL =  9

# --- CCI(34) + MA(52, CCI) ------------------------------------------------
CCI_PERIOD    = 34
CCI_MA_PERIOD = 52

# --- RSI(14) + MA(21, RSI) ------------------------------------------------
RSI_PERIOD    = 14
RSI_MA_PERIOD = 21

# --- Composite signal scoring ---------------------------------------------
SIGNAL_WEIGHTS: dict[str, float] = {
    "ema_cross": 0.30,
    "macd":      0.30,
    "cci":       0.20,
    "rsi":       0.20,
}
MIN_SIGNAL_SCORE   = 0.55
CROSSOVER_LOOKBACK = 3

# ==========================================================================
# Fyers broker credentials  (set via .env or environment variables)
# ==========================================================================
FYERS_APP_ID      = os.getenv("FYERS_APP_ID",      "")   # e.g. "XXXX-100"
FYERS_SECRET      = os.getenv("FYERS_SECRET",      "")
FYERS_REDIRECT_URI = os.getenv("FYERS_REDIRECT_URI", "http://127.0.0.1:8080/")
FYERS_TOKEN_FILE  = ".fyers_token"       # caches today's access token

# ==========================================================================
# Options parameters
# ==========================================================================
NIFTY_STRIKE_STEP = 50    # NIFTY strikes in multiples of ₹50
NIFTY_LOT_SIZE    = 75    # current lot size (update when NSE changes it)

# Strike offsets from ATM per signal direction
#   CE (bullish): buy slightly ITM call  → ATM - 100  (2 strikes below)
#   PE (bearish): buy slightly ITM put   → ATM + 100  (2 strikes above)
CE_STRIKE_OFFSET = -100
PE_STRIKE_OFFSET = +100

# Fyers NSE F&O symbol master (used to resolve exact option ticker)
SYMBOL_MASTER_URL   = "https://public.fyers.in/sym_details/NSE_FO.csv"
SYMBOL_MASTER_CACHE = ".nse_fo_symbols.csv"
SYMBOL_MASTER_TTL   = 3600  # seconds before re-downloading

# ==========================================================================
# Risk management
# ==========================================================================
ACCOUNT_CAPITAL    = 500_000   # ₹ capital available (update to your actual)
MAX_RISK_PER_TRADE = 0.02      # 2% max capital at risk per trade (full premium)

# Trailing stop on option premium
MIN_TRAIL_PCT = 0.20           # floor: never trail tighter than 20%
ATR_MULTIPLIER = 1.5           # trail = max(MIN_TRAIL_PCT, ATR_MULT * atr / entry)
MAX_LOSS_PCT  = 0.40           # hard stop: close if premium falls 40% from entry
TARGET_PCT    = 1.00           # hard target: close if premium doubles

MAX_TRADES_PER_DAY = 3         # maximum entries in a single session

# ==========================================================================
# Session timing (IST)
# ==========================================================================
MARKET_OPEN       = dtime(9, 15)
MARKET_CLOSE      = dtime(15, 30)
FORCE_CLOSE_TIME  = dtime(15, 20)   # force-exit all positions before this

SIGNAL_CHECK_INTERVAL   = 300   # seconds between signal re-evaluations (idle)
POSITION_CHECK_INTERVAL = 30    # seconds between trail checks (in position)
ORDER_FILL_WAIT         = 5     # seconds to wait before reading fill price

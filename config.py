
# config.py — Central Configuration for Fear & Greed Index

# All tunable parameters live here. If you want to change the RSI window
# from 14 to 21 days, you change it ONCE here — not hunt through 10 files.
# This is standard professional practice.

import os

# Base directory is wherever config.py lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data directories
RAW_DATA_DIR    = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR   = os.path.join(BASE_DIR, "data", "processed")

NIFTY_TICKER = "^NSEI"

VIX_TICKER = "^INDIAVIX"

HISTORY_YEARS = 5

# RSI — Relative Strength Index
# 14 days is the universally accepted default (Wilder's original parameter)
RSI_WINDOW = 14

# Volume spike detection
# If today's volume > VOLUME_SPIKE_MULTIPLIER * 20-day avg → spike detected
VOLUME_SPIKE_MULTIPLIER = 1.5   # 50% above average = spike
VOLUME_ROLLING_WINDOW   = 20   

# Returns momentum window
# We look at 20-day rolling return to capture medium-term sentiment
RETURNS_WINDOW = 20

# VIX smoothing — we smooth VIX over 5 days to reduce noise
VIX_SMOOTHING_WINDOW = 5

# VIX and PCR ---most reliable
# News sentiment is noisiest — lowest weight(would like to further classify its on category as on trusted/non trusted newsources)
# starting valuesto be tuned after backtesting

WEIGHTS = {
    "vix":       0.25,   # India VIX — strongest fear signal
    "rsi":       0.20,   # RSI — momentum / overbought-oversold
    "pcr":       0.20,   # Put-Call Ratio — options market sentiment
    "returns":   0.15,   # NIFTY rolling returns — price momentum
    "volume":    0.10,   # Volume spikes — conviction behind moves
    "sentiment": 0.10,   # News sentiment — weakest but adds context
}
#--------

THRESHOLDS = {
    "Extreme Fear":  (0,  25),
    "Fear":          (25, 45),
    "Neutral":       (45, 55),
    "Greed":         (55, 75),
    "Extreme Greed": (75, 100),
}


# How many days ahead to predict (1 = next day's direction)
ML_PREDICTION_HORIZON = 1

# Train/test split — 80% train, 20% test
ML_TEST_SIZE = 0.2

# Random seed for reproducibility (same seed = same results every run)
ML_RANDOM_SEED = 42

# =============================================================================
# NEWS SCRAPING SETTINGS
# =============================================================================

# Zerodha Pulse — aggregates all Indian financial news
NEWS_URL = "https://pulse.zerodha.com/"

# How many headlines to analyze per run
MAX_HEADLINES = 50

# Request headers — we pretend to be a browser
# Without this, some websites block Python requests
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# =============================================================================
# NSE PCR API
# =============================================================================

# NSE's internal JSON endpoint for NIFTY option chain
# This is the same data NSE's website uses internally
NSE_OPTION_CHAIN_URL = (
    "https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY"
)

# NSE requires these headers or it returns 403 Forbidden
NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept":          "application/json",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer":         "https://www.nseindia.com/",
}
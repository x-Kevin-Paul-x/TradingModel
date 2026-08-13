"""
MEtrad Configuration
====================
Central configuration for the entire trading system. All tunable parameters
live here so experiments are easy to reproduce. Each section explains WHY each
parameter matters -- the goal is to learn, not just trade.

LEARNING NOTES:
- Changing STOP_LOSS_PCT and TAKE_PROFIT_PCT lets you experiment with
  risk/reward ratios. A 1:2 risk/reward means your take-profit is 2x your
  stop-loss.
- MAX_POSITION_SIZE controls how much of your capital goes into one stock.
  Lower = more diversified but slower gains. Higher = concentrated but riskier.
- The ML hyperparameter grid controls model complexity. Deeper trees can
  overfit; lower learning rates need more estimators.
"""

import os
import sys
from datetime import datetime, timedelta
from dotenv import load_dotenv

# ── Load environment variables ──────────────────────────────────────────────
load_dotenv()

# ── API Configuration ───────────────────────────────────────────────────────
POLYGON_API_KEY = os.getenv("POLYGON_API_KEY")

if not POLYGON_API_KEY:
    print(
        "WARNING: POLYGON_API_KEY is not set. Create a .env file in the project "
        "root with:\n  POLYGON_API_KEY=your_key_here\n"
        "Get a free key at https://polygon.io/",
        file=sys.stderr,
    )

# ── Date Configuration ──────────────────────────────────────────────────────
# Polygon free tier gives ≤ 2 years of history. We use 2 years for training
# and the last 90 days as the out-of-sample test period.
END_DATE = datetime.now().strftime("%Y-%m-%d")
START_DATE = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
TEST_START_DATE = (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")

TRAINING_START_DATE = START_DATE
TRAINING_END_DATE = TEST_START_DATE
TEST_END_DATE = END_DATE

# ── Trading Configuration ───────────────────────────────────────────────────
INITIAL_CAPITAL = 100_000          # Starting paper money ($)
TRADING_SYMBOLS = ["AAPL", "GOOGL"]
TIMEFRAME = "1d"                   # Daily bars

# ── Risk Management ─────────────────────────────────────────────────────────
# LEARNING: These parameters form the backbone of any risk management system.
# - Stop-loss: max loss you tolerate per position before auto-selling.
# - Take-profit: target gain where you lock in profits.
# - Position sizing: prevents putting all eggs in one basket.
STOP_LOSS_PCT = 0.03               # 3% stop loss
TAKE_PROFIT_PCT = 0.06             # 6% take profit  (risk/reward ≈ 1:2)
MAX_POSITION_SIZE = 0.15           # Max 15% of portfolio in one position
MAX_HOLDINGS = 3                   # Max simultaneous positions
COMMISSION_PCT = 0.001             # 0.1% commission per trade (realistic estimate)

# Trade quality filters
MIN_VOL_THRESHOLD = 0.7            # Volume must be ≥ 70% of 20-day average
MIN_PROFIT_THRESHOLD = 0.002       # Expected move (ATR/price) must exceed 0.2%

# ── ML Model Configuration ──────────────────────────────────────────────────
# LEARNING: RANDOM_STATE ensures reproducibility. TEST_SIZE and VALIDATION_SIZE
# control how data is split. A common mistake is not having a validation set
# (leading to overfitting on the test set).
RANDOM_STATE = 42
TEST_SIZE = 0.2                    # 20% of data for final test
VALIDATION_SIZE = 0.2              # 20% of training data for validation

# Hyperparameter search space for XGBoost
# LEARNING: Grid search tries every combination. More values = exponentially
# slower. Start small, then expand the grid around the best values.
XGB_PARAM_GRID = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.8],
}

# ── Strategy Configuration ──────────────────────────────────────────────────
# Moving Average Strategy
MA_RSI_OVERSOLD = 30
MA_RSI_OVERBOUGHT = 70

# RSI Strategy
# LEARNING: RSI ranges 0-100. Traditionally, <30 = oversold (buy), >70 =
# overbought (sell). We use adaptive thresholds that widen during high
# volatility to avoid false signals.
RSI_OVERSOLD_BASE = 35
RSI_OVERBOUGHT_BASE = 65
RSI_ATR_WINDOW = 20
RSI_ATR_PERCENTILE_THRESHOLD = 0.7
RSI_OVERSOLD_VOLATILITY_ADJUSTED = 40
RSI_OVERBOUGHT_VOLATILITY_ADJUSTED = 60
RSI_VOLUME_WINDOW = 10
RSI_MOMENTUM_THRESHOLD = 0.02
RSI_COUNTER_TREND_WINDOW = 2
RSI_COUNTER_TREND_OVERSOLD = 40
RSI_COUNTER_TREND_OVERBOUGHT = 60
RSI_EXIT_LONG = 60
RSI_EXIT_SHORT = 40
RSI_ATR_FILTER_FACTOR = 0.5

# ── Feature Engineering ─────────────────────────────────────────────────────
# These are the columns the ML model uses as inputs. Each feature captures a
# different aspect of market behaviour (momentum, volatility, volume).
# LEARNING: Adding more features isn't always better — it can cause overfitting.
# Use feature importance and SHAP values to understand which matter most.
FEATURE_COLUMNS = [
    'returns', 'log_returns', 'rsi', 'macd', 'williams_r',
    'price_range', 'volume_ma_ratio', 'momentum_1d', 'momentum_5d',
    'momentum_20d', 'volatility_5d', 'volatility_20d',
    'price_sma20_ratio', 'price_sma50_ratio', 'volume_momentum',
    'volume_volatility', 'mfi',
]

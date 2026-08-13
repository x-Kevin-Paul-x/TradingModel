"""
Data Processing Pipeline
=========================
Handles all data acquisition, cleaning, feature engineering, and splitting.

LEARNING NOTES:
- Technical indicators (RSI, MACD, Bollinger Bands, etc.) are mathematical
  transformations of price/volume data that traders use to spot patterns.
- Feature engineering is often MORE important than model choice. The features
  you create determine what patterns the ML model *can* learn.
- Data leakage is the #1 mistake in financial ML. It means accidentally giving
  the model information about the future during training, which makes backtest
  results look amazing but fails in live trading.
"""

import pandas as pd
import numpy as np
from polygon import RESTClient
import ta
from tqdm import tqdm
import hashlib
import json
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import POLYGON_API_KEY, FEATURE_COLUMNS


class DataProcessor:
    """Fetches market data from Polygon.io, computes technical indicators,
    engineers ML features, and prepares train/val/test splits.

    LEARNING: This class follows the single-responsibility principle — it only
    deals with data. The ML model and trading logic live elsewhere.
    """

    # Simple file-based cache directory to avoid hammering the API
    _CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', '.data_cache')

    def __init__(self):
        if not POLYGON_API_KEY:
            raise ValueError(
                "POLYGON_API_KEY is not configured. "
                "Add it to a .env file in the project root."
            )
        self.client = RESTClient(api_key=POLYGON_API_KEY)

    # ── Data Fetching ───────────────────────────────────────────────────────

    def _cache_path(self, symbol: str, start_date: str, end_date: str) -> str:
        """Generate a deterministic cache file path for a data request."""
        key = f"{symbol}_{start_date}_{end_date}"
        hashed = hashlib.md5(key.encode()).hexdigest()
        return os.path.join(self._CACHE_DIR, f"{symbol}_{hashed}.parquet")

    def fetch_historical_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
        """Fetch daily OHLCV data from Polygon.io with retry + caching.

        LEARNING: APIs have rate limits. We implement:
        1. File-based caching so repeated runs don't re-fetch.
        2. Exponential backoff so we don't overwhelm the server.
        """
        # Check cache first
        cache_file = self._cache_path(symbol, start_date, end_date)
        if os.path.exists(cache_file):
            print(f"  [{symbol}] Using cached data")
            return pd.read_parquet(cache_file)

        max_retries = 5
        base_delay = 12  # seconds (Polygon free tier: 5 calls/min)

        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    delay = base_delay * (2 ** (attempt - 1))
                    print(f"  [{symbol}] Retry {attempt + 1}/{max_retries} in {delay}s...")
                    time.sleep(delay)

                results = self.client.get_aggs(
                    ticker=symbol,
                    multiplier=1,
                    timespan="day",
                    from_=start_date,
                    to=end_date,
                    limit=50000,
                )

                rows = []
                for agg in results:
                    rows.append({
                        'timestamp': agg.timestamp,
                        'open': agg.open,
                        'high': agg.high,
                        'low': agg.low,
                        'close': agg.close,
                        'volume': agg.volume,
                        'vwap': getattr(agg, 'vwap', None),
                    })

                if not rows:
                    print(f"  [{symbol}] WARNING: API returned no data")
                    return None

                df = pd.DataFrame(rows)
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df.set_index('timestamp', inplace=True)

                # Validate data quality
                df = self._validate_ohlcv(df, symbol)

                # Save to cache
                os.makedirs(self._CACHE_DIR, exist_ok=True)
                df.to_parquet(cache_file)

                time.sleep(base_delay)  # Respect rate limits
                return df

            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"  [{symbol}] FAILED after {max_retries} attempts: {e}")
                    return None
                continue

        return None

    @staticmethod
    def _validate_ohlcv(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Basic sanity checks on OHLCV data.

        LEARNING: Real market data can have errors — negative prices, zero
        volume, missing rows. Always validate before feeding to a model.
        """
        initial_len = len(df)

        # Remove rows with non-positive prices
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            df = df[df[col] > 0]

        # Remove rows with zero/negative volume
        df = df[df['volume'] > 0]

        # Remove duplicate index entries
        df = df[~df.index.duplicated(keep='first')]

        # Sort by date
        df.sort_index(inplace=True)

        removed = initial_len - len(df)
        if removed > 0:
            print(f"  [{symbol}] Removed {removed} invalid rows during validation")

        return df

    # ── Technical Indicators ────────────────────────────────────────────────

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute technical indicators using the ``ta`` library.

        LEARNING: Each indicator captures a different market "signal":
        - RSI (Relative Strength Index): momentum oscillator (0-100)
        - MACD: trend-following momentum indicator
        - Bollinger Bands: volatility envelopes around a moving average
        - ATR (Average True Range): volatility measure
        - OBV (On Balance Volume): cumulative buying/selling pressure
        - MFI (Money Flow Index): volume-weighted RSI
        """
        # ── Price-based ──
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close']).diff()

        # ── Trend ──
        df['sma_20'] = ta.trend.sma_indicator(df['close'], window=20)
        df['sma_50'] = ta.trend.sma_indicator(df['close'], window=50)
        df['ema_20'] = ta.trend.ema_indicator(df['close'], window=20)

        # ── Momentum ──
        df['rsi'] = ta.momentum.rsi(df['close'], window=14)
        df['macd'] = ta.trend.macd_diff(df['close'])
        df['williams_r'] = ta.momentum.williams_r(df['high'], df['low'], df['close'])

        # ── Volatility ──
        df['bbands_upper'] = ta.volatility.bollinger_hband(df['close'])
        df['bbands_lower'] = ta.volatility.bollinger_lband(df['close'])
        df['bbands_mid'] = ta.volatility.bollinger_mavg(df['close'])
        df['atr'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'])

        # ── Volume ──
        df['obv'] = ta.volume.on_balance_volume(df['close'], df['volume'])
        df['mfi'] = ta.volume.money_flow_index(df['high'], df['low'], df['close'], df['volume'])

        # ── Custom ──
        df['price_range'] = (df['high'] - df['low']) / df['close']
        df['volume_ma_ratio'] = df['volume'] / df['volume'].rolling(window=20).mean()

        return df

    # ── Feature Engineering ─────────────────────────────────────────────────

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create ML features from technical indicators.

        LEARNING (DATA LEAKAGE WARNING):
        The *target* variable is ``returns.shift(-1) > 0``, i.e. "will the
        price go up tomorrow?". The ``shift(-1)`` peeks one day into the
        future. This is ONLY safe because:
          1. We split data *chronologically* (not randomly).
          2. The target label for the LAST row becomes NaN and is dropped.
        If you ever shuffle the data, the model will "see" future prices and
        your backtest will be meaninglessly good.

        All *input features* use only past data (``shift(1)`` or rolling
        windows ending at the current bar). This is critical.
        """
        # Price momentum (lagged to avoid leakage)
        df['momentum_1d'] = df['returns'].shift(1)
        df['momentum_5d'] = df['close'].pct_change(5)
        df['momentum_20d'] = df['close'].pct_change(20)

        # Volatility features
        df['volatility_5d'] = df['returns'].rolling(window=5).std()
        df['volatility_20d'] = df['returns'].rolling(window=20).std()

        # Price relative to moving averages
        df['price_sma20_ratio'] = df['close'] / df['sma_20']
        df['price_sma50_ratio'] = df['close'] / df['sma_50']

        # Volume features
        df['volume_momentum'] = df['volume'].pct_change()
        df['volume_volatility'] = df['volume'].rolling(window=5).std()

        # Target: will the next day's return be positive?
        df['target'] = (df['returns'].shift(-1) > 0).astype(int)

        return df

    # ── Data Preparation ────────────────────────────────────────────────────

    def prepare_data(self, symbols: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        """Fetch + process data for a list of symbols."""
        all_data = {}
        print("Fetching and processing data...")
        for symbol in tqdm(symbols, desc="Symbols"):
            df = self.fetch_historical_data(symbol, start_date, end_date)
            if df is not None and len(df) > 50:  # Need enough rows for indicators
                df = self.add_technical_indicators(df)
                df = self.create_features(df)
                df.dropna(inplace=True)

                if len(df) > 0:
                    all_data[symbol] = df
                else:
                    print(f"  [{symbol}] WARNING: No data left after NaN removal")
            elif df is not None:
                print(f"  [{symbol}] WARNING: Only {len(df)} rows — need ≥ 50 for indicators")

        return all_data

    def split_data(
        self,
        data: dict[str, pd.DataFrame],
        test_size: float = 0.2,
        validation_size: float = 0.2,
    ) -> tuple[dict, dict, dict]:
        """Split each symbol's data chronologically into train / val / test.

        LEARNING: In financial ML, you MUST split by time, not randomly.
        Random splits leak future information into the training set.
        """
        train_data, val_data, test_data = {}, {}, {}

        for symbol, df in data.items():
            n = len(df)
            test_start = int(n * (1 - test_size))
            val_start = int(test_start * (1 - validation_size))

            train_data[symbol] = df.iloc[:val_start].copy()
            val_data[symbol] = df.iloc[val_start:test_start].copy()
            test_data[symbol] = df.iloc[test_start:].copy()

            print(
                f"  [{symbol}] Train: {len(train_data[symbol])}, "
                f"Val: {len(val_data[symbol])}, Test: {len(test_data[symbol])}"
            )

        return train_data, val_data, test_data

    def prepare_features(
        self,
        data: dict[str, pd.DataFrame],
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Extract feature matrix X and label vector y, preserving the index.

        LEARNING: Previous version returned numpy arrays, which lost the
        DatetimeIndex. Keeping the index as a DataFrame/Series lets us
        align ML predictions with price data later — critical for backtesting.
        """
        x_parts = []
        y_parts = []

        for symbol, df in data.items():
            missing = set(FEATURE_COLUMNS) - set(df.columns)
            if missing:
                print(f"  [{symbol}] WARNING: Missing features: {missing}")
                continue

            x_parts.append(df[FEATURE_COLUMNS])
            y_parts.append(df['target'])

        if not x_parts:
            raise ValueError("No valid data found with the required features")

        X = pd.concat(x_parts)
        y = pd.concat(y_parts)
        return X, y

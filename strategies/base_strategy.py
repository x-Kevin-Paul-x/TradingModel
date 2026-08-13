"""
Base Strategy
=============
Abstract base class that all trading strategies must extend.

LEARNING: This uses the Template Method pattern — the base class defines
the interface (generate_signals), and each subclass provides its own
implementation. This makes the trading bot strategy-agnostic.
"""

import pandas as pd


class BaseStrategy:
    """Abstract base class for trading strategies.

    Subclasses must implement ``generate_signals()`` which returns a
    DataFrame with a ``position`` column:
      +1 → open/add to long position (BUY)
      -1 → close position (SELL)
       0 → do nothing
    """

    def __init__(self, data: pd.DataFrame, ml_predictions=None):
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")
        if data.empty:
            raise ValueError("Data DataFrame is empty")
        self.data = data
        self.ml_predictions = ml_predictions

    def generate_signals(self) -> pd.DataFrame:
        raise NotImplementedError("Subclasses must implement generate_signals()")

"""
Moving Average Crossover Strategy
==================================
Generates BUY/SELL signals based on SMA crossovers, filtered by RSI,
momentum, and Bollinger Bands.

LEARNING: Moving average crossovers are one of the oldest trading signals.
- When a short-term MA (20-day) crosses ABOVE a long-term MA (50-day),
  it signals an uptrend ("golden cross").
- When it crosses BELOW, it signals a downtrend ("death cross").
- Using RSI and momentum as filters reduces false signals in choppy markets.
"""

import numpy as np
import pandas as pd
from strategies.base_strategy import BaseStrategy
from config import MA_RSI_OVERSOLD, MA_RSI_OVERBOUGHT


class MovingAverageStrategy(BaseStrategy):

    def generate_signals(self) -> pd.DataFrame:
        signals = pd.DataFrame(index=self.data.index)
        signals['signal'] = 0

        # Moving Average Crossover
        ma_crossover = (self.data['sma_20'] > self.data['sma_50']).astype(int)
        ma_crossunder = (self.data['sma_20'] < self.data['sma_50']).astype(int)

        # RSI Filter — avoid buying into overbought conditions
        rsi_oversold = (self.data['rsi'] < MA_RSI_OVERSOLD).astype(int)
        rsi_overbought = (self.data['rsi'] > MA_RSI_OVERBOUGHT).astype(int)

        # Momentum confirmation — short and medium term agree on direction
        momentum_filter = (self.data['momentum_5d'] * self.data['momentum_1d'] > 0).astype(int)

        buy_conditions = (
            (ma_crossover & rsi_oversold & momentum_filter) |
            (self.data['close'] < self.data['bbands_lower'])
        )
        sell_conditions = (
            (ma_crossunder & rsi_overbought) |
            (self.data['close'] > self.data['bbands_upper'])
        )

        # Integrate ML predictions if available
        if self.ml_predictions is not None:
            buy_conditions = buy_conditions & (self.ml_predictions == 1)
            sell_conditions = sell_conditions & (self.ml_predictions == 0)

        signals['signal'] = np.where(buy_conditions, 1, np.where(sell_conditions, -1, 0))
        signals['position'] = signals['signal'].diff().fillna(0)

        # Filter out low-volatility noise
        if 'atr' in self.data.columns:
            low_vol = self.data['atr'].abs() < self.data['atr'].mean()
            signals.loc[low_vol, 'position'] = 0

        return signals

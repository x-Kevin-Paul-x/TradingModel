import numpy as np
import pandas as pd
from strategies.base_strategy import BaseStrategy
from config import MA_RSI_OVERSOLD, MA_RSI_OVERBOUGHT

class MovingAverageStrategy(BaseStrategy):
    def __init__(self, data, ml_predictions=None):
        super().__init__(data, ml_predictions)

    def generate_signals(self):
        """Enhanced Moving Average Crossover Strategy with RSI Filter and optional ML confirmation."""
        signals = pd.DataFrame(index=self.data.index)
        signals['signal'] = 0

        # Moving Average Crossover
        ma_crossover = (self.data['sma_20'] > self.data['sma_50']).astype(int)
        ma_crossunder = (self.data['sma_20'] < self.data['sma_50']).astype(int)

        # RSI Filter
        rsi_oversold = (self.data['rsi'] < MA_RSI_OVERSOLD).astype(int)
        rsi_overbought = (self.data['rsi'] > MA_RSI_OVERBOUGHT).astype(int)

        # Momentum Filter
        momentum_filter = (self.data['momentum_5d'] * self.data['momentum_1d'] > 0).astype(int)

        # Define base buy and sell conditions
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
            buy_conditions &= (self.ml_predictions == 1)
            sell_conditions &= (self.ml_predictions == 0)

        # Generate signals
        signals['signal'] = np.where(buy_conditions, 1, np.where(sell_conditions, -1, 0))

        # Only get signal changes and filter out weak signals
        signals['position'] = signals['signal'].diff()
        signals.loc[abs(self.data['atr']) < self.data['atr'].mean(), 'position'] = 0

        return signals

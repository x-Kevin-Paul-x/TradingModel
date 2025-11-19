import numpy as np
import pandas as pd
from strategies.base_strategy import BaseStrategy
from config import (
    RSI_ATR_WINDOW, RSI_ATR_PERCENTILE_THRESHOLD, RSI_OVERSOLD_VOLATILITY_ADJUSTED,
    RSI_OVERSOLD_BASE, RSI_OVERBOUGHT_VOLATILITY_ADJUSTED, RSI_OVERBOUGHT_BASE,
    RSI_VOLUME_WINDOW, RSI_COUNTER_TREND_WINDOW, RSI_COUNTER_TREND_OVERSOLD,
    RSI_COUNTER_TREND_OVERBOUGHT, RSI_EXIT_LONG, RSI_EXIT_SHORT, RSI_ATR_FILTER_FACTOR
)

class RSIStrategy(BaseStrategy):
    def __init__(self, data, ml_predictions=None):
        super().__init__(data, ml_predictions)

    def generate_signals(self):
        """Enhanced RSI Strategy with Multiple Confirmations and optional ML integration."""
        signals = pd.DataFrame(index=self.data.index)
        signals['signal'] = 0

        # Dynamic RSI thresholds based on volatility
        atr_percentile = self.data['atr'].rolling(window=RSI_ATR_WINDOW).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
        rsi_oversold = np.where(atr_percentile > RSI_ATR_PERCENTILE_THRESHOLD, RSI_OVERSOLD_VOLATILITY_ADJUSTED, RSI_OVERSOLD_BASE)
        rsi_overbought = np.where(atr_percentile > RSI_ATR_PERCENTILE_THRESHOLD, RSI_OVERBOUGHT_VOLATILITY_ADJUSTED, RSI_OVERBOUGHT_BASE)

        # Volume conditions
        volume_active = self.data['volume'] > self.data['volume'].rolling(window=RSI_VOLUME_WINDOW).mean()

        # Trend conditions with momentum
        price_above_ema = self.data['close'] > self.data['ema_20']
        momentum_positive = self.data['momentum_5d'] > 0
        macd_signal = self.data['macd'] > 0

        # Base conditions for entry
        buy_setup = (
            (self.data['rsi'] < rsi_oversold) &
            (self.data['close'] > self.data['bbands_lower'])
        )
        sell_setup = (
            (self.data['rsi'] > rsi_overbought) &
            (self.data['close'] < self.data['bbands_upper'])
        )

        # Entry conditions with trend and momentum confirmation
        buy_setup &= (
            (price_above_ema & momentum_positive) |
            (macd_signal & self.data['rsi'].rolling(window=RSI_COUNTER_TREND_WINDOW).mean() < RSI_COUNTER_TREND_OVERSOLD)
        )
        sell_setup &= (
            (~price_above_ema & ~momentum_positive) |
            (~macd_signal & self.data['rsi'].rolling(window=RSI_COUNTER_TREND_WINDOW).mean() > RSI_COUNTER_TREND_OVERBOUGHT)
        )

        # Integrate ML predictions if available
        if self.ml_predictions is not None:
            buy_setup &= (self.ml_predictions == 1)
            sell_setup &= (self.ml_predictions == 0)

        # Generate base signals
        signals.loc[buy_setup, 'signal'] = 1
        signals.loc[sell_setup, 'signal'] = -1

        # Process exit signals
        long_exit = (
            (self.data['rsi'] > RSI_EXIT_LONG) |
            (self.data['close'] < self.data['sma_20']) |
            (self.data['momentum_1d'] < 0)
        )
        short_exit = (
            (self.data['rsi'] < RSI_EXIT_SHORT) |
            (self.data['close'] > self.data['sma_20']) |
            (self.data['momentum_1d'] > 0)
        )

        # Apply exit signals
        signals.loc[long_exit & (signals['signal'].shift(1) == 1), 'signal'] = -1
        signals.loc[short_exit & (signals['signal'].shift(1) == -1), 'signal'] = 1

        # Calculate final position changes
        signals['position'] = signals['signal'].diff()

        # Filter out weak signals
        signals.loc[abs(self.data['atr']) < self.data['atr'].mean() * RSI_ATR_FILTER_FACTOR, 'position'] = 0

        return signals

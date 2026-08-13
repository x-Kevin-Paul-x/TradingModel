"""
Momentum Strategy
=================
Multi-timeframe momentum analysis with volume-weighted signals and
volatility normalization.

LEARNING: Momentum is the idea that stocks that have been going up tend
to continue going up (and vice versa). This is one of the most robust
anomalies in finance. We look at momentum over 3 timeframes:
- 1 day (very short-term noise)
- 5 days (short-term trend)
- 20 days (medium-term trend)
When all three agree, the signal is stronger.
"""

import numpy as np
import pandas as pd
from strategies.base_strategy import BaseStrategy


class MomentumStrategy(BaseStrategy):

    def generate_signals(self) -> pd.DataFrame:
        signals = pd.DataFrame(index=self.data.index)
        signals['signal'] = 0

        # Multi-timeframe momentum
        mom_1d = self.data['momentum_1d']
        mom_5d = self.data['momentum_5d']
        mom_20d = self.data['momentum_20d']

        # Momentum acceleration (is the trend speeding up or slowing down?)
        acceleration = mom_5d - mom_5d.shift(1)

        # Volume-weighted confidence — strong momentum + high volume is more reliable
        vol_norm = self.data['volume_ma_ratio'].clip(lower=0.5)  # Avoid 0/NaN

        # ── Buy conditions ──
        # All timeframes positive AND momentum is accelerating AND volume supports
        buy_conditions = (
            (mom_5d > 0) &
            (mom_1d > 0) &
            (mom_20d > 0) &
            (acceleration > 0) &
            (vol_norm > 0.8)
        )

        # ── Sell conditions ──
        # All timeframes negative AND decelerating AND volume supports
        sell_conditions = (
            (mom_5d < 0) &
            (mom_1d < 0) &
            (mom_20d < 0) &
            (acceleration < 0) &
            (vol_norm > 0.8)
        )

        # ── ML integration ──
        if self.ml_predictions is not None:
            buy_conditions = buy_conditions & (self.ml_predictions == 1)
            sell_conditions = sell_conditions & (self.ml_predictions == 0)

        signals.loc[buy_conditions, 'signal'] = 1
        signals.loc[sell_conditions, 'signal'] = -1

        signals['position'] = signals['signal'].diff().fillna(0)

        return signals

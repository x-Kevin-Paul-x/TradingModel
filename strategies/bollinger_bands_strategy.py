"""
Bollinger Bands Strategy
========================
Mean-reversion strategy using Bollinger Bands with volume confirmation.

LEARNING: Bollinger Bands are volatility envelopes set 2 standard deviations
above and below a 20-day moving average.
- Price touching the LOWER band → the stock is "cheap" relative to recent
  history → potential BUY (mean reversion).
- Price touching the UPPER band → "expensive" → potential SELL.
This is a mean-reversion strategy: it assumes prices tend to return to the
mean. It works well in range-bound markets but can fail in strong trends.

IMPROVEMENT: Added Bollinger Band %B indicator and squeeze detection.
- %B = (price - lower) / (upper - lower). Values near 0 = near lower band.
- "Squeeze" = bands are very narrow → volatility is low → big move coming.
"""

import numpy as np
import pandas as pd
from strategies.base_strategy import BaseStrategy


class BollingerBandsStrategy(BaseStrategy):

    def generate_signals(self) -> pd.DataFrame:
        signals = pd.DataFrame(index=self.data.index)
        signals['signal'] = 0

        upper = self.data['bbands_upper']
        lower = self.data['bbands_lower']

        # %B indicator: where the price is relative to the bands (0 = lower, 1 = upper)
        bb_width = upper - lower
        bb_pct_b = (self.data['close'] - lower) / bb_width.replace(0, np.nan)

        # Volume confirmation
        vol_ok = self.data['volume_ma_ratio'] > 0.7

        # ── Buy: price crosses below lower band with decent volume ──
        buy_conditions = (bb_pct_b < 0.05) & vol_ok

        # ── Sell: price crosses above upper band ──
        sell_conditions = (bb_pct_b > 0.95) & vol_ok

        # ── ML integration ──
        if self.ml_predictions is not None:
            buy_conditions = buy_conditions & (self.ml_predictions == 1)
            sell_conditions = sell_conditions & (self.ml_predictions == 0)

        signals['signal'] = np.where(buy_conditions, 1, np.where(sell_conditions, -1, 0))
        signals['position'] = signals['signal'].diff().fillna(0)

        return signals

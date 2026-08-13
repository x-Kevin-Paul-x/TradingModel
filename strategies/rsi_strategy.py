"""
RSI Strategy (Advanced)
========================
Generates signals using RSI with dynamic volatility-adjusted thresholds,
volume confirmation, trend/counter-trend modes, and multiple exit conditions.

LEARNING: The Relative Strength Index (RSI) ranges 0-100.
- RSI < 30: "oversold" — price may have dropped too much, consider buying.
- RSI > 70: "overbought" — price may have risen too much, consider selling.
- We make these thresholds adaptive: in high-volatility periods, we widen them
  to avoid getting whipsawed by noise.
"""

import numpy as np
import pandas as pd
from strategies.base_strategy import BaseStrategy
from config import (
    RSI_ATR_WINDOW, RSI_ATR_PERCENTILE_THRESHOLD, RSI_OVERSOLD_VOLATILITY_ADJUSTED,
    RSI_OVERSOLD_BASE, RSI_OVERBOUGHT_VOLATILITY_ADJUSTED, RSI_OVERBOUGHT_BASE,
    RSI_VOLUME_WINDOW, RSI_COUNTER_TREND_WINDOW, RSI_COUNTER_TREND_OVERSOLD,
    RSI_COUNTER_TREND_OVERBOUGHT, RSI_EXIT_LONG, RSI_EXIT_SHORT, RSI_ATR_FILTER_FACTOR,
)


class RSIStrategy(BaseStrategy):

    def generate_signals(self) -> pd.DataFrame:
        signals = pd.DataFrame(index=self.data.index)
        signals['signal'] = 0

        # ── Dynamic RSI thresholds based on volatility ──
        atr_pct = self.data['atr'].rolling(window=RSI_ATR_WINDOW).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False,
        )
        rsi_oversold = np.where(
            atr_pct > RSI_ATR_PERCENTILE_THRESHOLD,
            RSI_OVERSOLD_VOLATILITY_ADJUSTED, RSI_OVERSOLD_BASE,
        )
        rsi_overbought = np.where(
            atr_pct > RSI_ATR_PERCENTILE_THRESHOLD,
            RSI_OVERBOUGHT_VOLATILITY_ADJUSTED, RSI_OVERBOUGHT_BASE,
        )

        # ── Volume confirmation ──
        volume_active = self.data['volume'] > self.data['volume'].rolling(window=RSI_VOLUME_WINDOW).mean()

        # ── Trend conditions ──
        price_above_ema = self.data['close'] > self.data['ema_20']
        momentum_positive = self.data['momentum_5d'] > 0
        macd_signal = self.data['macd'] > 0

        # ── Entry setups ──
        buy_setup = (
            (self.data['rsi'] < rsi_oversold) &
            (self.data['close'] > self.data['bbands_lower'])
        )
        sell_setup = (
            (self.data['rsi'] > rsi_overbought) &
            (self.data['close'] < self.data['bbands_upper'])
        )

        # Trend + counter-trend confirmation
        rsi_ma = self.data['rsi'].rolling(window=RSI_COUNTER_TREND_WINDOW).mean()

        buy_setup = buy_setup & (
            (price_above_ema & momentum_positive) |
            (macd_signal & (rsi_ma < RSI_COUNTER_TREND_OVERSOLD))
        )
        sell_setup = sell_setup & (
            (~price_above_ema & ~momentum_positive) |
            (~macd_signal & (rsi_ma > RSI_COUNTER_TREND_OVERBOUGHT))
        )

        # ── ML Integration ──
        if self.ml_predictions is not None:
            buy_setup = buy_setup & (self.ml_predictions == 1)
            sell_setup = sell_setup & (self.ml_predictions == 0)

        signals.loc[buy_setup, 'signal'] = 1
        signals.loc[sell_setup, 'signal'] = -1

        # ── Exit signals ──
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

        signals.loc[long_exit & (signals['signal'].shift(1) == 1), 'signal'] = -1
        signals.loc[short_exit & (signals['signal'].shift(1) == -1), 'signal'] = 1

        # ── Position changes ──
        signals['position'] = signals['signal'].diff().fillna(0)

        # Filter out weak signals in low-volatility environments
        if 'atr' in self.data.columns:
            low_vol = self.data['atr'].abs() < self.data['atr'].mean() * RSI_ATR_FILTER_FACTOR
            signals.loc[low_vol, 'position'] = 0

        return signals

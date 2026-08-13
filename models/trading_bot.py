"""
Trading Bot
===========
Simulates a paper-trading portfolio with risk management, position sizing,
and multi-strategy support.

LEARNING NOTES:
- A "paper trading" bot executes on historical data to see what *would* have
  happened. This is called backtesting.
- Real brokers charge commissions and you experience slippage (the price moves
  between your decision and execution). We model commissions here to make the
  simulation more realistic.
- Position sizing determines *how much* to buy — arguably more important than
  *when* to buy. The Kelly criterion and fixed-fraction methods are worth
  studying.

BUGS FIXED (vs. original version):
1. Strategy discovery failed for RSIStrategy (class name mismatch) and
   BollingerBandsStrategy (wrong filename). New approach: introspect modules
   for BaseStrategy subclasses instead of guessing class names.
2. BaseStrategy was accidentally loadable as a strategy.
3. winning_trades used capital deltas between consecutive trades — wrong.
   Now tracks actual round-trip profit per closed position.
4. Sharpe ratio used per-trade returns with √252 annualization, which is only
   valid for daily returns. Now uses daily portfolio snapshots.
5. Max drawdown only sampled at trade timestamps. Now tracks continuously.
6. Position sizes were fractional; stocks trade in whole shares.
7. No commission costs — added configurable commission.
8. Volume check always used iloc[-1] regardless of current bar.
"""

import inspect
import math
import os
import sys
from importlib import import_module

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class TradingBot:
    """Paper-trading engine with pluggable strategy support."""

    def __init__(self, initial_capital: float = config.INITIAL_CAPITAL):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions: dict = {}          # symbol → position dict
        self.trades_history: list[dict] = []
        self.daily_values: list[dict] = [] # Track portfolio value each day
        self.data: dict[str, pd.DataFrame] = {}
        self.strategies = self._discover_strategies()
        self._closed_trades: list[dict] = []  # Completed round-trips

    # ── Strategy Discovery ──────────────────────────────────────────────────

    @staticmethod
    def _discover_strategies() -> dict:
        """Auto-discover strategy classes by inspecting the strategies/ package.

        LEARNING: The old version guessed class names from filenames (e.g.,
        rsi → RsiStrategy). But the actual class was RSIStrategy, so it broke.
        This new version imports each module and finds all classes that inherit
        from BaseStrategy — much more robust.
        """
        from strategies.base_strategy import BaseStrategy

        strategies = {}
        strategy_dir = os.path.join(os.path.dirname(__file__), '..', 'strategies')

        for filename in sorted(os.listdir(strategy_dir)):
            if not filename.endswith('_strategy.py'):
                continue
            if filename == 'base_strategy.py':
                continue  # Skip the abstract base class

            module_name = f"strategies.{filename[:-3]}"
            try:
                module = import_module(module_name)
            except ImportError as e:
                print(f"  WARNING: Could not import {module_name}: {e}")
                continue

            # Find all concrete BaseStrategy subclasses in the module
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if issubclass(obj, BaseStrategy) and obj is not BaseStrategy:
                    # Use the filename (minus _strategy.py) as the strategy key
                    key = filename.replace('_strategy.py', '')
                    strategies[key] = obj
                    break  # One strategy per file

        if strategies:
            print(f"  Discovered strategies: {list(strategies.keys())}")
        return strategies

    # ── Data & Reset ────────────────────────────────────────────────────────

    def update_market_data(self, symbol: str, data: pd.DataFrame):
        """Store the full DataFrame for a symbol so execute_trade can check filters."""
        self.data[symbol] = data

    def reset(self):
        """Reset to initial state for a fresh backtest run."""
        self.capital = self.initial_capital
        self.positions.clear()
        self.trades_history.clear()
        self.daily_values.clear()
        self._closed_trades.clear()

    # ── Position Sizing ─────────────────────────────────────────────────────

    def calculate_position_size(self, price: float) -> int:
        """Calculate how many *whole* shares to buy.

        LEARNING: In real trading you can only buy whole shares (mostly).
        We also cap the position at MAX_POSITION_SIZE of the portfolio to
        prevent over-concentration.
        """
        max_value = self.capital * config.MAX_POSITION_SIZE
        shares = max_value / price
        return max(int(math.floor(shares)), 0)  # Whole shares only

    # ── Trade Execution ─────────────────────────────────────────────────────

    def execute_trade(
        self, symbol: str, price: float, action: str, size: int,
        timestamp, strategy: str,
    ) -> bool:
        """Execute a BUY or SELL with commission and risk filters.

        LEARNING: Every trade costs money (commission). Even a 0.1% commission
        adds up over hundreds of trades and can turn a profitable strategy into
        a losing one. This is why trade frequency matters.
        """
        size = int(size)  # Enforce whole shares
        if size <= 0:
            return False

        # Volume filter — use the row matching this timestamp, not iloc[-1]
        if symbol in self.data and 'volume_ma_ratio' in self.data[symbol].columns:
            if timestamp in self.data[symbol].index:
                vol_ratio = self.data[symbol].loc[timestamp, 'volume_ma_ratio']
                if vol_ratio < config.MIN_VOL_THRESHOLD:
                    return False

        commission = price * size * config.COMMISSION_PCT

        if action == 'BUY':
            if len(self.positions) >= config.MAX_HOLDINGS:
                return False
            total_cost = price * size + commission
            if total_cost > self.capital:
                return False

            # ATR-based profitability filter
            if symbol in self.data and 'atr' in self.data[symbol].columns:
                if timestamp in self.data[symbol].index:
                    atr = self.data[symbol].loc[timestamp, 'atr']
                    if (atr / price) < config.MIN_PROFIT_THRESHOLD:
                        return False

            self.capital -= total_cost

            if symbol in self.positions:
                # Average into existing position
                pos = self.positions[symbol]
                new_total = pos['avg_price'] * pos['size'] + price * size
                pos['size'] += size
                pos['avg_price'] = new_total / pos['size']
            else:
                self.positions[symbol] = {
                    'size': size,
                    'avg_price': price,
                    'stop_loss': price * (1 - config.STOP_LOSS_PCT),
                    'take_profit': price * (1 + config.TAKE_PROFIT_PCT),
                    'entry_time': timestamp,
                }

        elif action == 'SELL':
            if symbol not in self.positions:
                return False
            pos = self.positions[symbol]
            sell_size = min(size, pos['size'])
            proceeds = price * sell_size - commission
            self.capital += proceeds

            # Record closed trade profit for accurate win/loss tracking
            entry_cost = pos['avg_price'] * sell_size
            self._closed_trades.append({
                'symbol': symbol,
                'entry_price': pos['avg_price'],
                'exit_price': price,
                'size': sell_size,
                'profit': proceeds - entry_cost,
                'return_pct': (price - pos['avg_price']) / pos['avg_price'],
                'entry_time': pos['entry_time'],
                'exit_time': timestamp,
                'strategy': strategy,
            })

            pos['size'] -= sell_size
            if pos['size'] <= 0:
                del self.positions[symbol]

        else:
            return False

        self.trades_history.append({
            'timestamp': timestamp,
            'symbol': symbol,
            'action': action,
            'price': price,
            'size': size,
            'commission': commission,
            'capital': self.capital,
            'strategy': strategy,
        })
        return True

    # ── Exit Signals ────────────────────────────────────────────────────────

    def check_exit_signals(self, symbol: str, current_price: float, timestamp) -> bool:
        """Check stop-loss and take-profit levels.

        LEARNING: Stop-loss protects you from catastrophic single-trade losses.
        Take-profit locks in gains before a reversal. Together they define
        your risk/reward ratio.
        """
        if symbol not in self.positions:
            return False

        pos = self.positions[symbol]
        if current_price <= pos['stop_loss']:
            return self.execute_trade(symbol, current_price, 'SELL', pos['size'], timestamp, 'stop_loss')
        if current_price >= pos['take_profit']:
            return self.execute_trade(symbol, current_price, 'SELL', pos['size'], timestamp, 'take_profit')
        return False

    # ── Strategy Execution ──────────────────────────────────────────────────

    def run_strategy(self, data: pd.DataFrame, strategy: str = 'moving_average',
                     ml_predictions=None):
        """Run a named strategy on price data.

        The strategy generates signals; this method translates them into trades.
        """
        symbol = data.name if hasattr(data, 'name') else 'UNKNOWN'
        self.update_market_data(symbol, data)

        if strategy not in self.strategies:
            available = list(self.strategies.keys())
            raise ValueError(f"Unknown strategy: '{strategy}'. Available: {available}")

        strategy_class = self.strategies[strategy]
        strategy_instance = strategy_class(data, ml_predictions)
        signals = strategy_instance.generate_signals()

        for timestamp, row in data.iterrows():
            # Always check exits first
            self.check_exit_signals(symbol, row['close'], timestamp)

            pos_signal = signals.loc[timestamp, 'position'] if timestamp in signals.index else 0

            # Handle NaN from .diff() on the first row
            if pd.isna(pos_signal):
                continue

            if pos_signal > 0:
                size = self.calculate_position_size(row['close'])
                if size > 0:
                    self.execute_trade(symbol, row['close'], 'BUY', size, timestamp, strategy)
            elif pos_signal < 0 and symbol in self.positions:
                self.execute_trade(
                    symbol, row['close'], 'SELL',
                    self.positions[symbol]['size'], timestamp, strategy,
                )

            # Record daily portfolio value (for proper Sharpe/drawdown calc)
            portfolio_value = self._get_portfolio_value(data, timestamp)
            self.daily_values.append({'date': timestamp, 'value': portfolio_value})

    # ── Portfolio Valuation ─────────────────────────────────────────────────

    def _get_portfolio_value(self, current_data: pd.DataFrame = None, timestamp=None) -> float:
        """Calculate total portfolio value (cash + market value of positions).

        LEARNING: Portfolio value should use CURRENT market price, not the
        average entry price. The old code used avg_price which under/over-
        counted the actual value.
        """
        value = self.capital
        for sym, pos in self.positions.items():
            if current_data is not None and timestamp in current_data.index:
                current_price = current_data.loc[timestamp, 'close']
            elif sym in self.data and len(self.data[sym]) > 0:
                current_price = self.data[sym]['close'].iloc[-1]
            else:
                current_price = pos['avg_price']  # Fallback
            value += pos['size'] * current_price
        return value

    # ── Performance Metrics ─────────────────────────────────────────────────

    def get_performance_metrics(self) -> dict:
        """Calculate comprehensive performance metrics.

        LEARNING: The most important metrics in trading:
        - Total Return: How much money you made/lost overall.
        - Sharpe Ratio: Return per unit of risk. >1 is decent, >2 is great.
        - Max Drawdown: Largest peak-to-trough decline. Measures worst-case pain.
        - Win Rate: % of closed trades that were profitable.
        """
        if not self.trades_history:
            return {
                'total_return': 0, 'total_trades': 0, 'winning_trades': 0,
                'losing_trades': 0, 'win_rate': 0, 'final_capital': self.initial_capital,
                'max_drawdown': 0, 'sharpe_ratio': 0, 'total_commissions': 0,
                'avg_trade_return': 0, 'best_strategy': 'N/A',
            }

        final_value = self._get_portfolio_value()
        total_return = (final_value - self.initial_capital) / self.initial_capital

        # Commission tracking
        trades_df = pd.DataFrame(self.trades_history)
        total_commissions = trades_df['commission'].sum()

        # Win/loss from closed round-trip trades (not capital deltas!)
        winning = [t for t in self._closed_trades if t['profit'] > 0]
        losing = [t for t in self._closed_trades if t['profit'] <= 0]
        n_closed = len(self._closed_trades)
        win_rate = len(winning) / n_closed if n_closed > 0 else 0
        avg_return = (
            np.mean([t['return_pct'] for t in self._closed_trades])
            if self._closed_trades else 0
        )

        return {
            'total_return': total_return,
            'total_trades': len(trades_df),
            'winning_trades': len(winning),
            'losing_trades': len(losing),
            'win_rate': win_rate,
            'final_capital': final_value,
            'max_drawdown': self._calculate_max_drawdown(),
            'sharpe_ratio': self._calculate_sharpe_ratio(),
            'total_commissions': total_commissions,
            'avg_trade_return': avg_return,
        }

    def _calculate_max_drawdown(self) -> float:
        """Max drawdown from daily portfolio values.

        LEARNING: Max drawdown answers: "If I invested at the worst possible
        time and sold at the worst possible time, how much would I lose?"
        It's the single most important risk metric.
        """
        if not self.daily_values:
            return 0
        values = pd.Series([d['value'] for d in self.daily_values])
        peak = values.expanding().max()
        drawdown = (values - peak) / peak
        return abs(drawdown.min())

    def _calculate_sharpe_ratio(self) -> float:
        """Annualized Sharpe ratio from daily portfolio returns.

        LEARNING: Sharpe = mean(daily returns) / std(daily returns) × √252.
        We use 252 because there are ~252 trading days in a year. Using
        per-trade returns with √252 is a common mistake — it only works
        if you trade exactly once per day.
        """
        if len(self.daily_values) < 2:
            return 0
        values = pd.Series([d['value'] for d in self.daily_values])
        # De-duplicate timestamps (multiple trades on same day)
        values = values.groupby(level=0).last() if values.index.duplicated().any() else values
        returns = values.pct_change().dropna()
        if returns.empty or returns.std() == 0:
            return 0
        return float(np.sqrt(252) * returns.mean() / returns.std())

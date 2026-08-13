"""
Tests for the TradingBot class.
Run with: python -m pytest tests/ -v
"""

import unittest
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.trading_bot import TradingBot
import config


class TestTradingBot(unittest.TestCase):

    def setUp(self):
        self.bot = TradingBot(initial_capital=10_000)
        mock_data = pd.DataFrame({
            'open': [99, 101, 104, 102, 97],
            'high': [101, 103, 106, 104, 99],
            'low': [98, 100, 103, 101, 96],
            'close': [100, 102, 105, 103, 98],
            'volume': [1000, 1100, 1200, 1050, 1300],
            'volume_ma_ratio': [1.0, 1.1, 1.2, 1.05, 1.3],
            'atr': [2.0, 2.1, 2.2, 2.1, 2.3],
        }, index=pd.to_datetime([
            '2023-01-01', '2023-01-02', '2023-01-03', '2023-01-04', '2023-01-05',
        ]))
        self.symbol = 'TEST'
        self.bot.update_market_data(self.symbol, mock_data)

    def test_initial_state(self):
        self.assertEqual(self.bot.capital, 10_000)
        self.assertEqual(len(self.bot.positions), 0)
        self.assertEqual(len(self.bot.trades_history), 0)

    def test_position_size_whole_shares(self):
        """Position size should be an integer (whole shares)."""
        size = self.bot.calculate_position_size(price=100)
        self.assertIsInstance(size, int)
        # max_value = 10000 * 0.15 = 1500, at $100 → 15 shares
        self.assertEqual(size, 15)

    def test_execute_buy(self):
        ts = pd.to_datetime('2023-01-01')
        ok = self.bot.execute_trade(self.symbol, 100, 'BUY', 10, ts, 'test')
        self.assertTrue(ok)
        self.assertIn(self.symbol, self.bot.positions)
        self.assertEqual(self.bot.positions[self.symbol]['size'], 10)
        # Capital = 10000 - (100*10) - commission
        commission = 100 * 10 * config.COMMISSION_PCT
        self.assertAlmostEqual(self.bot.capital, 10_000 - 1000 - commission)

    def test_execute_sell(self):
        ts1 = pd.to_datetime('2023-01-01')
        ts2 = pd.to_datetime('2023-01-02')
        self.bot.execute_trade(self.symbol, 100, 'BUY', 10, ts1, 'test')
        ok = self.bot.execute_trade(self.symbol, 105, 'SELL', 10, ts2, 'test')
        self.assertTrue(ok)
        self.assertNotIn(self.symbol, self.bot.positions)
        # Should have recorded a closed trade
        self.assertEqual(len(self.bot._closed_trades), 1)
        self.assertGreater(self.bot._closed_trades[0]['profit'], 0)

    def test_stop_loss(self):
        ts1 = pd.to_datetime('2023-01-01')
        ts2 = pd.to_datetime('2023-01-02')
        self.bot.execute_trade(self.symbol, 100, 'BUY', 10, ts1, 'test')
        # Stop loss at 100 * (1-0.03) = 97. Price drops to 95 → triggers.
        triggered = self.bot.check_exit_signals(self.symbol, 95, ts2)
        self.assertTrue(triggered)
        self.assertNotIn(self.symbol, self.bot.positions)
        self.assertEqual(self.bot.trades_history[-1]['strategy'], 'stop_loss')

    def test_take_profit(self):
        ts1 = pd.to_datetime('2023-01-01')
        ts2 = pd.to_datetime('2023-01-02')
        self.bot.execute_trade(self.symbol, 100, 'BUY', 10, ts1, 'test')
        # Take profit at 100 * (1+0.06) = 106. Price rises to 107 → triggers.
        triggered = self.bot.check_exit_signals(self.symbol, 107, ts2)
        self.assertTrue(triggered)
        self.assertNotIn(self.symbol, self.bot.positions)
        self.assertEqual(self.bot.trades_history[-1]['strategy'], 'take_profit')

    def test_max_holdings_limit(self):
        """Cannot open more positions than MAX_HOLDINGS."""
        for i in range(config.MAX_HOLDINGS):
            sym = f"SYM{i}"
            self.bot.update_market_data(sym, self.bot.data[self.symbol])
            self.bot.execute_trade(
                sym, 100, 'BUY', 5, pd.to_datetime(f'2023-01-0{i+1}'), 'test',
            )
        # Next buy should be rejected
        extra = self.bot.execute_trade('EXTRA', 100, 'BUY', 5, pd.to_datetime('2023-01-06'), 'test')
        self.assertFalse(extra)

    def test_sell_without_position_fails(self):
        ts = pd.to_datetime('2023-01-01')
        ok = self.bot.execute_trade(self.symbol, 100, 'SELL', 10, ts, 'test')
        self.assertFalse(ok)

    def test_reset(self):
        ts = pd.to_datetime('2023-01-01')
        self.bot.execute_trade(self.symbol, 100, 'BUY', 5, ts, 'test')
        self.bot.reset()
        self.assertEqual(self.bot.capital, 10_000)
        self.assertEqual(len(self.bot.positions), 0)
        self.assertEqual(len(self.bot.trades_history), 0)
        self.assertEqual(len(self.bot._closed_trades), 0)

    def test_strategy_discovery(self):
        """Should discover at least moving_average, rsi, momentum, bollinger_bands."""
        strats = self.bot.strategies
        for name in ['moving_average', 'rsi', 'momentum', 'bollinger_bands']:
            self.assertIn(name, strats, f"Strategy '{name}' not discovered")

    def test_performance_metrics_no_trades(self):
        metrics = self.bot.get_performance_metrics()
        self.assertEqual(metrics['total_return'], 0)
        self.assertEqual(metrics['total_trades'], 0)


if __name__ == '__main__':
    unittest.main()

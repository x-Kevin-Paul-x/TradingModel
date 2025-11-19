import numpy as np
import pandas as pd
from datetime import datetime
import sys
import os
from importlib import import_module

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class TradingBot:
    def __init__(self, initial_capital=config.INITIAL_CAPITAL):
        self.initial_capital = initial_capital
        self.capital = initial_capital
        self.positions = {}
        self.trades_history = []
        self.data = {}  # Store market data for each symbol
        self.strategies = self._discover_strategies()

    def _discover_strategies(self):
        """Dynamically discovers and loads available trading strategies."""
        strategies = {}
        strategy_path = os.path.join(os.path.dirname(__file__), '..', 'strategies')
        for filename in os.listdir(strategy_path):
            if filename.endswith('_strategy.py'):
                module_name = f"strategies.{filename[:-3]}"
                strategy_name = filename[:-12]
                try:
                    module = import_module(module_name)
                    # Convention: Strategy class is CamelCase version of snake_case filename
                    class_name = "".join(word.capitalize() for word in strategy_name.split('_')) + "Strategy"
                    strategies[strategy_name] = getattr(module, class_name)
                except (ImportError, AttributeError) as e:
                    print(f"Could not load strategy {strategy_name}: {e}")
        return strategies

    def update_market_data(self, symbol, data):
        """Update market data for a symbol"""
        self.data[symbol] = data
        
    def reset(self):
        """Reset the bot to initial state"""
        self.capital = self.initial_capital
        self.positions = {}
        self.trades_history = []
        
    def calculate_position_size(self, price):
        """Calculate position size based on risk management rules"""
        max_position_value = self.capital * config.MAX_POSITION_SIZE
        return min(max_position_value / price, self.capital / price)
    
    def execute_trade(self, symbol, price, action, size, timestamp, strategy):
        """Execute a trade and update positions with enhanced risk management"""
        if 'volume_ma_ratio' in self.data[symbol] and self.data[symbol]['volume_ma_ratio'].iloc[-1] < config.MIN_VOL_THRESHOLD:
            return False

        if action == 'BUY':
            if len(self.positions) >= config.MAX_HOLDINGS or price * size > self.capital:
                return False
            if 'atr' in self.data[symbol] and (self.data[symbol]['atr'].iloc[-1] / price) < config.MIN_PROFIT_THRESHOLD:
                return False
                
            self.capital -= price * size
            if symbol in self.positions:
                self.positions[symbol]['avg_price'] = (self.positions[symbol]['avg_price'] * self.positions[symbol]['size'] + price * size) / (self.positions[symbol]['size'] + size)
                self.positions[symbol]['size'] += size
            else:
                self.positions[symbol] = {
                    'size': size, 'avg_price': price,
                    'stop_loss': price * (1 - config.STOP_LOSS_PCT),
                    'take_profit': price * (1 + config.TAKE_PROFIT_PCT),
                    'entry_time': timestamp
                }
        elif action == 'SELL':
            if symbol not in self.positions or self.positions[symbol]['size'] < size:
                return False
            self.capital += price * size
            self.positions[symbol]['size'] -= size
            if self.positions[symbol]['size'] <= 0:
                del self.positions[symbol]
                
        self.trades_history.append({
            'timestamp': timestamp, 'symbol': symbol, 'action': action, 'price': price,
            'size': size, 'capital': self.capital, 'strategy': strategy
        })
        return True
        
    def check_exit_signals(self, symbol, current_price, timestamp):
        """Check if any exit signals are triggered"""
        if symbol in self.positions:
            position = self.positions[symbol]
            if current_price <= position['stop_loss']:
                self.execute_trade(symbol, current_price, 'SELL', position['size'], timestamp, 'stop_loss')
                return True
            if current_price >= position['take_profit']:
                self.execute_trade(symbol, current_price, 'SELL', position['size'], timestamp, 'take_profit')
                return True
        return False
        
    def run_strategy(self, data, strategy='moving_average', ml_predictions=None):
        """Run specified trading strategy"""
        symbol = data.name if hasattr(data, 'name') else 'UNKNOWN'
        self.update_market_data(symbol, data)

        if strategy not in self.strategies:
            raise ValueError(f"Unknown strategy: {strategy}")

        strategy_class = self.strategies[strategy]
        strategy_instance = strategy_class(data, ml_predictions)
        signals = strategy_instance.generate_signals()

        for timestamp, row in data.iterrows():
            self.check_exit_signals(symbol, row['close'], timestamp)
            if signals.loc[timestamp, 'position'] == 1:
                size = self.calculate_position_size(row['close'])
                if size > 0:
                    self.execute_trade(symbol, row['close'], 'BUY', size, timestamp, strategy)
            elif signals.loc[timestamp, 'position'] == -1 and symbol in self.positions:
                self.execute_trade(symbol, row['close'], 'SELL', self.positions[symbol]['size'], timestamp, strategy)
                    
    def get_performance_metrics(self):
        """Calculate performance metrics"""
        if not self.trades_history:
            return {'total_return': 0, 'total_trades': 0, 'winning_trades': 0,
                    'final_capital': self.initial_capital, 'max_drawdown': 0, 'sharpe_ratio': 0}
            
        trades_df = pd.DataFrame(self.trades_history)
        trades_df['timestamp'] = pd.to_datetime(trades_df['timestamp'])

        final_capital = self.capital + sum(p['size'] * p['avg_price'] for p in self.positions.values())

        return {
            'total_return': (final_capital - self.initial_capital) / self.initial_capital,
            'total_trades': len(trades_df),
            'winning_trades': len(trades_df[trades_df['capital'] > trades_df['capital'].shift(1)]),
            'final_capital': final_capital,
            'max_drawdown': self.calculate_max_drawdown(trades_df),
            'sharpe_ratio': self.calculate_sharpe_ratio(trades_df)
        }
        
    def calculate_max_drawdown(self, trades_df):
        """Calculate maximum drawdown"""
        capital_series = trades_df['capital'].append(pd.Series([self.capital]), ignore_index=True)
        rolling_max = capital_series.expanding(min_periods=1).max()
        return abs((capital_series / rolling_max - 1).min())
        
    def calculate_sharpe_ratio(self, trades_df):
        """Calculate Sharpe ratio"""
        if len(trades_df) < 2: return 0
        returns = trades_df['capital'].pct_change().dropna()
        if returns.empty or returns.std() == 0: return 0
        return np.sqrt(252) * returns.mean() / returns.std()

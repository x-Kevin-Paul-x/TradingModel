import pandas as pd
from strategies.base_strategy import BaseStrategy

class MomentumStrategy(BaseStrategy):
    def __init__(self, data, ml_predictions=None):
        super().__init__(data, ml_predictions)

    def generate_signals(self):
        """Price Momentum Strategy with optional ML confirmation."""
        signals = pd.DataFrame(index=self.data.index)
        signals['signal'] = 0

        # Define base buy and sell conditions
        buy_conditions = (self.data['momentum_5d'] > 0) & (self.data['momentum_1d'] > self.data['momentum_5d'])
        sell_conditions = (self.data['momentum_5d'] < 0) & (self.data['momentum_1d'] < self.data['momentum_5d'])

        # Integrate ML predictions if available
        if self.ml_predictions is not None:
            buy_conditions &= (self.ml_predictions == 1)
            sell_conditions &= (self.ml_predictions == 0)

        # Apply signals
        signals.loc[buy_conditions, 'signal'] = 1
        signals.loc[sell_conditions, 'signal'] = -1

        signals['position'] = signals['signal'].diff()

        return signals

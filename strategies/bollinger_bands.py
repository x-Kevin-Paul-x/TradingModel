import numpy as np
import pandas as pd
from strategies.base_strategy import BaseStrategy

class BollingerBandsStrategy(BaseStrategy):
    def __init__(self, data, ml_predictions=None):
        super().__init__(data, ml_predictions)

    def generate_signals(self):
        """Bollinger Bands trading strategy."""
        signals = pd.DataFrame(index=self.data.index)
        signals['signal'] = 0

        # Define buy and sell conditions
        buy_conditions = self.data['close'] < self.data['bbands_lower']
        sell_conditions = self.data['close'] > self.data['bbands_upper']

        # Integrate ML predictions if available
        if self.ml_predictions is not None:
            buy_conditions &= (self.ml_predictions == 1)
            sell_conditions &= (self.ml_predictions == 0)

        # Generate signals
        signals['signal'] = np.where(buy_conditions, 1, np.where(sell_conditions, -1, 0))
        signals['position'] = signals['signal'].diff()

        return signals

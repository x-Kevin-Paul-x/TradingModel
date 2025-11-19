import pandas as pd

class BaseStrategy:
    def __init__(self, data, ml_predictions=None):
        if not isinstance(data, pd.DataFrame):
            raise ValueError("Data must be a pandas DataFrame")
        self.data = data
        self.ml_predictions = ml_predictions

    def generate_signals(self):
        """
        This method should be implemented by subclasses to generate trading signals.
        It should return a DataFrame with a 'position' column, where:
        - 1 indicates a buy signal
        - -1 indicates a sell signal
        - 0 indicates no signal
        """
        raise NotImplementedError("generate_signals() must be implemented by the subclass")

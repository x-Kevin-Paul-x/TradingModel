"""
Tests for the MLModel class.
Run with: python -m pytest tests/ -v
"""

import unittest
import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.ml_model import MLModel
from config import FEATURE_COLUMNS


class TestMLModel(unittest.TestCase):

    def setUp(self):
        self.model = MLModel(algorithm='xgboost')
        n_samples = 100
        self.X_train = pd.DataFrame(
            np.random.rand(n_samples, len(FEATURE_COLUMNS)),
            columns=FEATURE_COLUMNS,
        )
        self.y_train = pd.Series(np.random.randint(0, 2, n_samples))

    def test_scaler_fitting(self):
        """Scaler should be fitted after training."""
        self.model.train(self.X_train, self.y_train)
        self.assertIsNotNone(self.model.scaler.mean_)
        self.assertEqual(len(self.model.scaler.mean_), len(FEATURE_COLUMNS))

    def test_scaler_transformation(self):
        """Scaled data should be roughly zero-mean."""
        self.model.train(self.X_train, self.y_train)
        X_test = pd.DataFrame(
            np.random.rand(50, len(FEATURE_COLUMNS)), columns=FEATURE_COLUMNS,
        )
        X_scaled = self.model.scaler.transform(X_test)
        self.assertTrue(np.all(np.abs(X_scaled.mean(axis=0)) < 1.5))

    def test_predict(self):
        """Predict should return an array of correct length."""
        self.model.train(self.X_train, self.y_train)
        X_test = pd.DataFrame(
            np.random.rand(50, len(FEATURE_COLUMNS)), columns=FEATURE_COLUMNS,
        )
        predictions = self.model.predict(X_test)
        self.assertEqual(len(predictions), 50)
        self.assertTrue(set(predictions).issubset({0, 1}))

    def test_evaluate(self):
        """Evaluate should return standard classification metrics."""
        self.model.train(self.X_train, self.y_train)
        X_test = pd.DataFrame(
            np.random.rand(50, len(FEATURE_COLUMNS)), columns=FEATURE_COLUMNS,
        )
        y_test = pd.Series(np.random.randint(0, 2, 50))
        metrics = self.model.evaluate(X_test, y_test)
        self.assertIn('accuracy', metrics)
        self.assertIn('f1', metrics)
        self.assertGreaterEqual(metrics['accuracy'], 0)
        self.assertLessEqual(metrics['accuracy'], 1)

    def test_get_top_features(self):
        """After training, top features should be available."""
        self.model.train(self.X_train, self.y_train)
        top = self.model.get_top_features(5)
        self.assertEqual(len(top), 5)
        self.assertIn('feature', top.columns)
        self.assertIn('importance', top.columns)

    def test_get_top_features_before_training(self):
        """Before training, should return empty DataFrame."""
        top = self.model.get_top_features()
        self.assertTrue(top.empty)

    def test_tune_hyperparameters(self):
        """Hyperparameter tuning should return best params and score."""
        result = self.model.tune_hyperparameters(
            self.X_train, self.y_train,
            param_grid={'n_estimators': [50], 'max_depth': [3]},
            cv=2,
        )
        self.assertIn('best_params', result)
        self.assertIn('best_score', result)
        self.assertIsNotNone(self.model.best_params)


if __name__ == '__main__':
    unittest.main()

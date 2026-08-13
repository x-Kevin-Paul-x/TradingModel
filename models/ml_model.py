"""
Machine Learning Model
======================
XGBoost-based classifier for predicting next-day price direction.

LEARNING NOTES:
- XGBoost is a gradient-boosted tree ensemble. Think of it as building many
  small decision trees sequentially, where each new tree tries to correct the
  mistakes of the previous ones.
- StandardScaler normalizes features to mean=0, std=1. Tree models (XGBoost)
  don't *need* scaling, but it helps feature selection and SHAP explanations.
- Grid search tries every combination of hyperparameters. For larger spaces,
  consider RandomizedSearchCV or Bayesian optimization (Optuna).
- SHAP values explain *why* the model made each prediction, not just how
  important each feature is on average.

BUGS FIXED (vs. original version):
1. Scaler was re-fitted inside tune_hyperparameters(), overwriting the fitted
   scaler from train(). Now tune() fits scaler once as first step.
2. Feature selection used an unfitted model — moved to post-training.
3. early_stopping_rounds was a deprecated fit() kwarg in newer XGBoost;
   now set via constructor parameter.
4. Bare except clauses replaced with explicit exception types.
5. Matplotlib figures weren't closed → memory leak. Added plt.close().
6. get_top_features() was incomplete (truncated source).
7. cross_validate() was incomplete — fully implemented now.
"""

import json
import os
import sys
import uuid
from datetime import datetime

import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — prevents tkinter errors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, learning_curve
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RANDOM_STATE


class MLModel:
    """Wraps an sklearn-compatible classifier with scaling, feature selection,
    hyperparameter tuning, and model explanation utilities.
    """

    def __init__(self, algorithm: str = 'xgboost', params: dict | None = None):
        """Initialise the model.

        Args:
            algorithm: 'xgboost', 'rf', or 'lgbm'.
            params: Override default hyperparameters.
        """
        self.algorithm = algorithm
        self.version = str(uuid.uuid4())[:8]
        params = params or {}

        if algorithm == 'xgboost':
            defaults = {
                'n_estimators': 100,
                'max_depth': 5,
                'learning_rate': 0.01,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': RANDOM_STATE,
                'eval_metric': 'logloss',
                'early_stopping_rounds': 20,  # Set here, NOT in fit()
            }
            defaults.update(params)
            self.model = XGBClassifier(**defaults)

        elif algorithm == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            defaults = {
                'n_estimators': 100,
                'max_depth': 10,
                'random_state': RANDOM_STATE,
            }
            defaults.update(params)
            self.model = RandomForestClassifier(**defaults)

        elif algorithm == 'lgbm':
            try:
                import lightgbm as lgb
            except ImportError as exc:
                raise ImportError(
                    "LightGBM is not installed. Run: pip install lightgbm"
                ) from exc
            defaults = {
                'n_estimators': 100,
                'learning_rate': 0.01,
                'random_state': RANDOM_STATE,
            }
            defaults.update(params)
            self.model = lgb.LGBMClassifier(**defaults)

        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

        self.scaler = StandardScaler()
        self.feature_selector = None
        self.best_params = None
        self.selected_features = None
        self.feature_importance = None

    # ── Training ────────────────────────────────────────────────────────────

    def train(
        self,
        X_train: pd.DataFrame,
        y_train,
        X_val: pd.DataFrame | None = None,
        y_val=None,
        feature_selection: bool = False,
    ):
        """Train the model, optionally with validation-based early stopping.

        LEARNING: Early stopping monitors validation loss and stops training
        when it stops improving. This is the simplest way to prevent
        overfitting in gradient-boosted models.
        """
        # Fit scaler on training data (this is the AUTHORITATIVE fit)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_df = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)

        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            X_val_df = pd.DataFrame(X_val_scaled, columns=X_val.columns, index=X_val.index)
            eval_set = [(X_train_df, y_train), (X_val_df, y_val)]

            # XGBoost and LightGBM support eval_set natively
            if hasattr(self.model, 'get_booster') or self.algorithm == 'lgbm':
                self.model.fit(X_train_df, y_train, eval_set=eval_set, verbose=False)
            else:
                self.model.fit(X_train_df, y_train)
        else:
            # No validation set → remove early stopping to avoid XGBoost warning
            if hasattr(self.model, 'early_stopping_rounds'):
                self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X_train_df, y_train)

        # Feature selection AFTER training (the model must be fitted first)
        if feature_selection:
            self._select_features(X_train_df, y_train)

        # Store feature importance
        self._save_feature_importance(X_train.columns)

    def _save_feature_importance(self, columns):
        """Cache feature importance from the trained model."""
        if hasattr(self.model, 'feature_importances_'):
            features = self.selected_features if self.selected_features else list(columns)
            importances = self.model.feature_importances_
            # Handle length mismatch from feature selection
            if len(features) != len(importances):
                features = [f"feature_{i}" for i in range(len(importances))]
            self.feature_importance = pd.DataFrame({
                'feature': features,
                'importance': importances,
            }).sort_values('importance', ascending=False).reset_index(drop=True)

    def _select_features(self, X: pd.DataFrame, y, threshold: str = 'median'):
        """Select important features based on the *trained* model's importance.

        LEARNING: Fewer features = simpler model = less overfitting. Feature
        selection removes noisy inputs that hurt more than they help.
        """
        selector = SelectFromModel(self.model, threshold=threshold, prefit=True)
        self.selected_features = X.columns[selector.get_support()].tolist()
        self.feature_selector = selector
        print(f"  Selected {len(self.selected_features)}/{len(X.columns)} features")
        return self.selected_features

    # ── Prediction ──────────────────────────────────────────────────────────

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class labels (0 or 1)."""
        X_scaled = self.scaler.transform(X)
        X_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        if self.selected_features:
            X_df = X_df[self.selected_features]
        return self.model.predict(X_df)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities."""
        X_scaled = self.scaler.transform(X)
        X_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        if self.selected_features:
            X_df = X_df[self.selected_features]
        return self.model.predict_proba(X_df)

    # ── Evaluation ──────────────────────────────────────────────────────────

    def evaluate(self, X: pd.DataFrame, y, detailed: bool = False) -> dict:
        """Compute classification metrics.

        LEARNING: Accuracy alone is misleading for imbalanced datasets.
        Always look at precision (how many predicted buys were correct),
        recall (how many actual buys did we catch), and F1 (harmonic mean).
        """
        predictions = self.predict(X)

        metrics = {
            'accuracy': accuracy_score(y, predictions),
            'precision': precision_score(y, predictions, zero_division=0),
            'recall': recall_score(y, predictions, zero_division=0),
            'f1': f1_score(y, predictions, zero_division=0),
        }

        if detailed:
            metrics['confusion_matrix'] = confusion_matrix(y, predictions)
            try:
                proba = self.predict_proba(X)
                metrics['avg_confidence'] = float(np.mean(np.max(proba, axis=1)))
            except Exception:
                metrics['avg_confidence'] = None

        return metrics

    # ── Hyperparameter Tuning ───────────────────────────────────────────────

    def tune_hyperparameters(
        self, X: pd.DataFrame, y, param_grid: dict, cv: int = 5, scoring: str = 'f1'
    ) -> dict:
        """Grid search for the best hyperparameters.

        LEARNING: Grid search is exhaustive but slow. For a 4-parameter grid
        with 2 values each, that's 2^4 = 16 fits × cv folds = 80 model trains.
        For larger grids, consider RandomizedSearchCV or Optuna.

        NOTE: This method fits the scaler. Call this BEFORE train() if you
        want to use the same scaler for both tuning and training.
        """
        X_scaled = self.scaler.fit_transform(X)
        X_df = pd.DataFrame(X_scaled, columns=X.columns)

        if self.selected_features:
            X_df = X_df[self.selected_features]

        # Create a clean model without early_stopping_rounds for grid search
        base_params = {k: v for k, v in self.model.get_params().items()
                       if k != 'early_stopping_rounds'}
        base_model = self.model.__class__(**base_params)

        grid_search = GridSearchCV(
            base_model, param_grid, cv=cv, scoring=scoring, n_jobs=-1, verbose=1,
        )
        grid_search.fit(X_df, y)

        self.best_params = grid_search.best_params_
        self.model = grid_search.best_estimator_

        # Restore early stopping for subsequent train() calls
        if self.algorithm == 'xgboost':
            self.model.set_params(early_stopping_rounds=20)

        self._save_feature_importance(X.columns)

        return {'best_params': self.best_params, 'best_score': grid_search.best_score_}

    # ── Diagnostics ─────────────────────────────────────────────────────────

    def plot_learning_curves(
        self, X: pd.DataFrame, y, cv: int = 5,
        train_sizes=np.linspace(0.1, 1.0, 5),
    ) -> str:
        """Generate learning curves to diagnose overfitting/underfitting.

        LEARNING: If training score >> validation score → overfitting.
        If both are low → underfitting. The gap tells you if more data
        or a simpler model would help.
        """
        X_scaled = self.scaler.transform(X)
        X_df = pd.DataFrame(X_scaled, columns=X.columns)

        sizes, train_scores, test_scores = learning_curve(
            self.model, X_df, y, cv=cv, train_sizes=train_sizes, scoring='f1',
        )

        train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
        test_mean, test_std = test_scores.mean(axis=1), test_scores.std(axis=1)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title("Learning Curves")
        ax.set_xlabel("Training Examples")
        ax.set_ylabel("F1 Score")
        ax.grid(True, alpha=0.3)
        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="b")
        ax.fill_between(sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color="r")
        ax.plot(sizes, train_mean, 'o-', color="b", label="Training score")
        ax.plot(sizes, test_mean, 'o-', color="r", label="Cross-validation score")
        ax.legend(loc="best")

        os.makedirs('models/plots', exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        path = f'models/plots/learning_curve_{self.algorithm}_{ts}.png'
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)  # Prevent memory leak

        return path

    def explain_model(self, X: pd.DataFrame, max_display: int = 10) -> dict | None:
        """Generate SHAP value explanations.

        LEARNING: SHAP values show the contribution of each feature to each
        individual prediction. Positive SHAP = pushes prediction toward "buy";
        negative = pushes toward "sell". This is invaluable for understanding
        and trusting your model.
        """
        try:
            X_scaled = self.scaler.transform(X)
            X_df = pd.DataFrame(X_scaled, columns=X.columns)
            if self.selected_features:
                X_df = X_df[self.selected_features]

            explainer = shap.Explainer(self.model, X_df)
            shap_values = explainer(X_df)

            fig = plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_df, plot_type="bar", max_display=max_display, show=False)

            os.makedirs('models/explanations', exist_ok=True)
            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            path = f'models/explanations/shap_summary_{self.algorithm}_{ts}.png'
            plt.savefig(path, bbox_inches='tight')
            plt.close(fig)

            return {'shap_values': shap_values, 'plot_path': path}

        except Exception as e:
            print(f"Error generating SHAP values: {e}")
            return None

    # ── Feature Importance ──────────────────────────────────────────────────

    def get_top_features(self, n: int = 10) -> pd.DataFrame:
        """Return the top *n* most important features as a DataFrame.

        Returns an empty DataFrame if the model hasn't been trained yet.
        """
        if self.feature_importance is not None and len(self.feature_importance) > 0:
            return self.feature_importance.head(n)
        return pd.DataFrame(columns=['feature', 'importance'])

    # ── Persistence ─────────────────────────────────────────────────────────

    def save_model(self, path: str = 'models/saved') -> dict:
        """Save model, scaler, and metadata to disk."""
        os.makedirs(path, exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')

        model_path = os.path.join(path, f'{self.algorithm}_model_{self.version}_{ts}.joblib')
        scaler_path = os.path.join(path, f'scaler_{self.version}_{ts}.joblib')
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)

        fs_path = None
        if self.feature_selector is not None:
            fs_path = os.path.join(path, f'feature_selector_{self.version}_{ts}.joblib')
            joblib.dump(self.feature_selector, fs_path)

        imp_path = None
        if self.feature_importance is not None:
            imp_path = os.path.join(path, f'feature_importance_{self.version}_{ts}.csv')
            self.feature_importance.to_csv(imp_path, index=False)

        metadata = {
            'algorithm': self.algorithm,
            'version': self.version,
            'timestamp': ts,
            'selected_features': self.selected_features,
            'best_params': self.best_params,
        }
        meta_path = os.path.join(path, f'metadata_{self.version}_{ts}.json')
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        return {
            'model_path': model_path,
            'scaler_path': scaler_path,
            'feature_selector_path': fs_path,
            'importance_path': imp_path,
            'metadata_path': meta_path,
        }

    def load_model(self, model_path: str, scaler_path: str,
                   feature_selector_path: str | None = None,
                   metadata_path: str | None = None):
        """Restore a previously saved model."""
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

        if feature_selector_path:
            self.feature_selector = joblib.load(feature_selector_path)

        if metadata_path:
            with open(metadata_path, 'r') as f:
                meta = json.load(f)
            self.algorithm = meta.get('algorithm', 'xgboost')
            self.version = meta.get('version', str(uuid.uuid4())[:8])
            self.selected_features = meta.get('selected_features')
            self.best_params = meta.get('best_params')

    # ── Cross-Validation ────────────────────────────────────────────────────

    def cross_validate(self, X: pd.DataFrame, y, cv: int = 5) -> dict:
        """Run k-fold cross-validation and return averaged metrics.

        LEARNING: Cross-validation gives a more robust estimate of model
        performance than a single train/test split. Each fold gets a turn
        as the test set. We use StratifiedKFold to preserve the class balance
        in each fold.
        """
        kf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
        metrics_list = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
            X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
            y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]

            # Fit a fresh scaler per fold to avoid leakage
            scaler = StandardScaler()
            X_ft = pd.DataFrame(scaler.fit_transform(X_fold_train), columns=X.columns)
            X_fv = pd.DataFrame(scaler.transform(X_fold_val), columns=X.columns)

            model_copy = self.model.__class__(**{
                k: v for k, v in self.model.get_params().items()
                if k != 'early_stopping_rounds'
            })
            model_copy.fit(X_ft, y_fold_train)
            preds = model_copy.predict(X_fv)

            metrics_list.append({
                'fold': fold,
                'accuracy': accuracy_score(y_fold_val, preds),
                'precision': precision_score(y_fold_val, preds, zero_division=0),
                'recall': recall_score(y_fold_val, preds, zero_division=0),
                'f1': f1_score(y_fold_val, preds, zero_division=0),
            })

        avg_metrics = pd.DataFrame(metrics_list).drop(columns='fold').mean().to_dict()
        return avg_metrics

"""
Simulation Runner
=================
Orchestrates the full pipeline: data fetch → ML training → backtesting
across multiple strategies → performance comparison.

LEARNING NOTES:
- This is the "glue" module that connects data processing, ML, and trading.
- We run every discovered strategy and pick the best one by total return.
- The ML model predicts next-day direction; strategies can use those
  predictions as an additional filter to boost signal quality.

BUGS FIXED:
1. Feature alignment: prepare_features now returns DataFrames (not numpy
   arrays), so ML predictions keep their DatetimeIndex and align with price
   data.
2. All discovered strategies are compared (including Bollinger Bands, which
   was previously missing).
3. Results dict now has a consistent shape for both app.py and run.py.
4. Added error handling for individual symbol failures.
"""

import pandas as pd
from utils.data_processor import DataProcessor
from models.ml_model import MLModel
from models.trading_bot import TradingBot
from config import (
    INITIAL_CAPITAL, TEST_SIZE, VALIDATION_SIZE, XGB_PARAM_GRID, FEATURE_COLUMNS,
)


def run_simulation(
    symbols: list[str],
    start_date: str,
    end_date: str,
    initial_capital: float = INITIAL_CAPITAL,
    progress_callback=None,
) -> dict | None:
    """Run the complete trading simulation.

    Args:
        symbols: Stock tickers to trade.
        start_date: Training period start (YYYY-MM-DD).
        end_date: Test period end (YYYY-MM-DD).
        initial_capital: Starting capital in dollars.
        progress_callback: Optional callable(pct, message) for UI updates.

    Returns:
        Dictionary with results, or None if data fetching fails.
    """

    def _progress(pct: int, msg: str):
        print(f"  [{pct:3d}%] {msg}")
        if progress_callback:
            progress_callback(pct, msg)

    _progress(0, "Initialising components...")
    data_processor = DataProcessor()
    model = MLModel(algorithm='xgboost')

    # ── 1. Data Fetching & Preparation ──────────────────────────────────
    _progress(5, "Fetching and processing market data...")
    data = data_processor.prepare_data(symbols, start_date, end_date)

    if not data:
        print("ERROR: No data available. Check your API key and date range.")
        return None

    _progress(20, "Splitting data into train / val / test...")
    train_data, val_data, test_data = data_processor.split_data(
        data, test_size=TEST_SIZE, validation_size=VALIDATION_SIZE,
    )

    # ── 2. Prepare ML Features ──────────────────────────────────────────
    _progress(25, "Preparing feature matrices...")
    X_train, y_train = data_processor.prepare_features(train_data)
    X_val, y_val = data_processor.prepare_features(val_data)
    X_test, y_test = data_processor.prepare_features(test_data)

    # ── 3. Hyperparameter Tuning ────────────────────────────────────────
    _progress(30, "Tuning XGBoost hyperparameters (this takes a minute)...")
    tuning_results = model.tune_hyperparameters(
        X_train, y_train, param_grid=XGB_PARAM_GRID, cv=3, scoring='f1',
    )
    _progress(50, f"Best params: {tuning_results['best_params']} "
                   f"(F1={tuning_results['best_score']:.4f})")

    # Re-train with best params on train+val for final model
    _progress(55, "Training final model with validation early-stopping...")
    model.train(X_train, y_train, X_val, y_val)

    # Evaluate on test set
    ml_metrics = model.evaluate(X_test, y_test, detailed=True)
    _progress(60, f"ML Test Accuracy={ml_metrics['accuracy']:.3f}, "
                   f"F1={ml_metrics['f1']:.3f}")

    # ── 4. Pure ML Strategy Backtest ────────────────────────────────────
    _progress(65, "Backtesting pure ML strategy...")
    ml_bot = TradingBot(initial_capital=initial_capital)

    for symbol, sym_data in test_data.items():
        try:
            sym_X, _ = data_processor.prepare_features({symbol: sym_data})
            predictions = model.predict(sym_X)

            signals = pd.DataFrame(index=sym_data.index[:len(predictions)])
            signals['signal'] = predictions
            signals['position'] = signals['signal'].diff().fillna(0)

            ml_bot.update_market_data(symbol, sym_data)
            for ts, row in sym_data.iterrows():
                ml_bot.check_exit_signals(symbol, row['close'], ts)
                if ts in signals.index:
                    pos = signals.loc[ts, 'position']
                    if pos > 0:
                        size = ml_bot.calculate_position_size(row['close'])
                        if size > 0:
                            ml_bot.execute_trade(symbol, row['close'], 'BUY', size, ts, 'ml_strategy')
                    elif pos < 0 and symbol in ml_bot.positions:
                        ml_bot.execute_trade(
                            symbol, row['close'], 'SELL',
                            ml_bot.positions[symbol]['size'], ts, 'ml_strategy',
                        )
        except Exception as e:
            print(f"  WARNING: ML backtest failed for {symbol}: {e}")

    # ── 5. Strategy Comparison with ML Enhancement ──────────────────────
    _progress(70, "Generating ML predictions for strategy integration...")
    all_predictions = {}
    for symbol, sym_data in test_data.items():
        try:
            sym_X, _ = data_processor.prepare_features({symbol: sym_data})
            preds = model.predict(sym_X)
            all_predictions[symbol] = pd.Series(
                preds, index=sym_data.index[:len(preds)], name="ml_prediction",
            )
        except Exception as e:
            print(f"  WARNING: Prediction failed for {symbol}: {e}")

    # Discover all available strategies from the trading bot
    test_bot = TradingBot(initial_capital=initial_capital)
    available_strategies = list(test_bot.strategies.keys())
    _progress(75, f"Comparing strategies: {available_strategies}")

    best_strategy = None
    best_return = float('-inf')
    strategy_results = {}

    for i, strategy_name in enumerate(available_strategies):
        _progress(
            75 + int(20 * (i + 1) / len(available_strategies)),
            f"Testing '{strategy_name}' strategy...",
        )
        test_bot.reset()

        for symbol, sym_data in test_data.items():
            ml_preds = all_predictions.get(symbol)
            try:
                test_bot.run_strategy(sym_data, strategy=strategy_name, ml_predictions=ml_preds)
            except Exception as e:
                print(f"  WARNING: {strategy_name} failed on {symbol}: {e}")

        metrics = test_bot.get_performance_metrics()
        strategy_results[strategy_name] = metrics
        ret = metrics['total_return']
        print(f"    {strategy_name}: return={ret*100:.2f}%, "
              f"sharpe={metrics['sharpe_ratio']:.2f}, "
              f"drawdown={metrics['max_drawdown']*100:.2f}%")

        if ret > best_return:
            best_return = ret
            best_strategy = strategy_name

    # ── 6. Final run with best strategy ─────────────────────────────────
    _progress(95, f"Final run with best strategy: '{best_strategy}'")
    final_bot = TradingBot(initial_capital=initial_capital)
    for symbol, sym_data in test_data.items():
        ml_preds = all_predictions.get(symbol)
        try:
            final_bot.run_strategy(sym_data, strategy=best_strategy, ml_predictions=ml_preds)
        except Exception as e:
            print(f"  WARNING: Final run failed on {symbol}: {e}")

    _progress(100, "Simulation complete!")

    return {
        # ML-only strategy results
        'ml_bot_metrics': ml_bot.get_performance_metrics(),
        'ml_classification_metrics': ml_metrics,
        # Best rule-based strategy results
        'bot_metrics': final_bot.get_performance_metrics(),
        'trading_bot': final_bot,
        'ml_model': model,
        'test_data': test_data,
        'best_strategy': best_strategy,
        'strategy_comparison': strategy_results,
    }


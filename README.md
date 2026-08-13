# MEtrad — Algorithmic Trading Learning Lab

> **A hands-on project to learn machine learning, technical analysis, and algorithmic trading through experimentation.**

MEtrad is a paper-trading simulator that combines an XGBoost ML model with four rule-based trading strategies. It fetches real market data from Polygon.io, engineers features from 15+ technical indicators, trains a classifier, and backtests multiple strategies — all through an interactive Streamlit dashboard or a CLI runner.

---

## What You'll Learn

| Area | Concepts |
|---|---|
| **Machine Learning** | Feature engineering, XGBoost, hyperparameter tuning, cross-validation, SHAP explanations, overfitting vs. underfitting |
| **Technical Analysis** | RSI, MACD, Bollinger Bands, moving averages, ATR, volume indicators |
| **Trading Systems** | Backtesting, position sizing, stop-loss/take-profit, commission modeling, Sharpe ratio, max drawdown |
| **Software Design** | Strategy pattern, auto-discovery, data pipelines, API caching, modular architecture |
| **Data Science** | Data leakage prevention, chronological splitting, feature importance, return distributions |

---

## Architecture

```
MEtrad/
├── app.py                    ← Streamlit dashboard (frontend)
├── run.py                    ← CLI entry point
├── config.py                 ← All tunable parameters (one place)
├── simulation_runner.py      ← Orchestrates the full pipeline
├── models/
│   ├── ml_model.py           ← XGBoost wrapper (train/predict/explain)
│   └── trading_bot.py        ← Paper-trading engine + strategy runner
├── strategies/
│   ├── base_strategy.py      ← Abstract base class (Template Method pattern)
│   ├── moving_average_strategy.py
│   ├── rsi_strategy.py
│   ├── momentum_strategy.py
│   └── bollinger_bands_strategy.py
├── utils/
│   ├── data_processor.py     ← Data fetching, indicators, feature engineering
│   └── visualization.py      ← Plotly chart generators
├── tests/
│   ├── test_ml_model.py
│   └── test_trading_bot.py
└── requirements.txt
```

### Data Flow

```
Polygon.io API → DataProcessor → Technical Indicators → Feature Engineering
                                                              ↓
                                              ┌──── ML Model (XGBoost) ────┐
                                              │   train / tune / predict   │
                                              └────────────┬───────────────┘
                                                           ↓
                                              ML predictions + Price data
                                                           ↓
                                              ┌──── TradingBot ────────────┐
                                              │  Strategy 1: Moving Avg    │
                                              │  Strategy 2: RSI           │
                                              │  Strategy 3: Momentum      │
                                              │  Strategy 4: Bollinger     │
                                              └────────────┬───────────────┘
                                                           ↓
                                              Performance Comparison Table
                                              Best strategy is selected
```

---

## Quick Start

### Prerequisites
- Python 3.10+
- A free [Polygon.io API key](https://polygon.io/)

### Installation

```bash
git clone https://github.com/x-Kevin-Paul-x/TradingModel.git
cd TradingModel
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
POLYGON_API_KEY=your_key_here
```

Then edit `config.py` to experiment with parameters:

```python
INITIAL_CAPITAL = 100_000      # Starting capital
TRADING_SYMBOLS = ["AAPL", "GOOGL"]  # Stocks to trade
STOP_LOSS_PCT = 0.03           # 3% stop loss
TAKE_PROFIT_PCT = 0.06         # 6% take profit (1:2 risk/reward)
MAX_POSITION_SIZE = 0.15       # Max 15% in one stock
COMMISSION_PCT = 0.001         # 0.1% commission per trade
```

### Run

**Interactive Dashboard:**
```bash
streamlit run app.py
```

**CLI (uses defaults from config.py):**
```bash
python run.py
```

**Run Tests:**
```bash
python -m pytest tests/ -v
```

---

## Trading Strategies

All strategies auto-discovered at runtime. Add a new `*_strategy.py` file in `strategies/` and it's automatically available.

### 1. Moving Average Crossover
- **Signal:** SMA-20 crosses above/below SMA-50
- **Filters:** RSI, momentum direction, Bollinger Band touches
- **Best for:** Trending markets

### 2. RSI (Relative Strength Index)
- **Signal:** Dynamic RSI thresholds that adapt to volatility
- **Filters:** Volume confirmation, EMA trend, MACD, counter-trend detection
- **Best for:** Range-bound markets with clear overbought/oversold zones

### 3. Momentum
- **Signal:** Multi-timeframe momentum (1d, 5d, 20d) all agreeing
- **Filters:** Momentum acceleration, volume-weighted confidence
- **Best for:** Strong trending markets with high conviction moves

### 4. Bollinger Bands
- **Signal:** Price near lower band (%B < 0.05) → BUY; near upper band (%B > 0.95) → SELL
- **Filters:** Volume confirmation
- **Best for:** Mean-reverting, range-bound markets

All strategies can be enhanced with ML predictions — when the ML model agrees with the technical signal, the trade is taken; otherwise it's filtered out.

---

## ML Model

The XGBoost classifier predicts: *"Will the stock price be higher tomorrow?"*

**Features used (17 total):**
- Price: returns, log returns
- Momentum: 1-day, 5-day, 20-day, RSI, Williams %R, MACD
- Volatility: 5-day, 20-day rolling std, ATR, price range
- Volume: volume/MA ratio, volume momentum, volume volatility, MFI
- Relative: price/SMA20 ratio, price/SMA50 ratio

**Training pipeline:**
1. Grid search over hyperparameters (n_estimators, max_depth, learning_rate)
2. Early stopping with validation set to prevent overfitting
3. Feature importance tracking + SHAP explanations

---

## Risk Management

| Protection | Description |
|---|---|
| **Stop-Loss** | Auto-sell at 3% loss (configurable) |
| **Take-Profit** | Auto-sell at 6% gain |
| **Position Sizing** | Max 15% of capital in one stock, whole shares only |
| **Max Holdings** | Max 3 simultaneous positions |
| **Commission** | 0.1% per trade (realistic friction) |
| **Volume Filter** | Skip trades when volume < 70% of 20-day average |
| **ATR Filter** | Skip trades when expected move is too small |

---

## Performance Metrics

| Metric | What It Measures |
|---|---|
| **Total Return** | Overall profit/loss as a percentage |
| **Sharpe Ratio** | Return per unit of risk (from daily returns, annualized ×√252) |
| **Max Drawdown** | Largest peak-to-trough decline (from daily portfolio values) |
| **Win Rate** | Percentage of closed round-trip trades that were profitable |
| **Total Commissions** | Cumulative trading costs |

---

## Experiments to Try

This project is designed for experimentation. Here are some ideas:

1. **Change risk/reward ratio** — What happens with 2% stop-loss and 10% take-profit?
2. **Add more symbols** — Does diversification (5+ stocks) improve the Sharpe ratio?
3. **Tune the ML model** — Expand `XGB_PARAM_GRID` in config.py. Try Random Forest or LightGBM.
4. **Create a new strategy** — Add `strategies/your_strategy.py` extending `BaseStrategy`. It's auto-discovered.
5. **Feature engineering** — Add new indicators in `data_processor.py` (e.g., Stochastic Oscillator, ADX).
6. **Walk-forward optimization** — Instead of one train/test split, retrain monthly.
7. **Compare ML-only vs. rule-based vs. hybrid** — The simulation already does this!
8. **Examine SHAP values** — Run `model.explain_model(X_test)` to see why the model makes each prediction.

---

## Known Limitations

These are intentional simplifications for learning. Real trading is harder.

- **No live trading** — Paper trading only. Connecting to a real broker requires order management, partial fills, etc.
- **No slippage modeling** — We assume you get the exact closing price. In reality, large orders move the price.
- **Daily bars only** — Intraday strategies (1m, 5m) would need different data handling.
- **No short selling** — The bot only goes long (buys then sells).
- **Look-ahead bias risk** — The target variable uses `shift(-1)`, which is safe with chronological splitting but dangerous if you shuffle data.
- **Free API tier limits** — Polygon free tier: 5 calls/min, 2 years of history. Caching helps.

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Write tests for new functionality
4. Ensure `python -m pytest tests/ -v` passes
5. Open a Pull Request

---

*Built for learning. Trade at your own risk.*

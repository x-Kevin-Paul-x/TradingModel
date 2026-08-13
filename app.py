"""
MEtrad Dashboard
================
Interactive Streamlit UI for running trading simulations and exploring results.

FRONTEND BUGS FIXED (vs. original):
1. Fake progress bar ran BEFORE the simulation — now uses real callback.
2. No error handling — now catches and displays exceptions gracefully.
3. Theme toggle did nothing but showed a confusing toast. Removed.
4. No input validation — now checks for empty symbols, invalid date ranges.
5. External image URL (emojicdn.elk.sh) could fail. Replaced with emoji text.
6. Double "Simulation complete!" messages. Fixed.
7. Charts showed ALL trades for ALL symbols, not filtered per symbol. Fixed.
8. No way to configure capital or strategy. Added sidebar controls.
9. CSS targeted internal st-emotion-cache-* classes that break on updates.
   Replaced with more robust selectors.
10. Missing ML model accuracy + comparison table. Added.
"""

import streamlit as st
from datetime import date, timedelta

# ── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="MEtrad Trading Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (stable selectors only) ──────────────────────────────────────
st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px 16px;
    }
    div[data-testid="stMetricLabel"] { color: #8b949e; }
    div[data-testid="stMetricValue"] { color: #c9d1d9; }
    section[data-testid="stSidebar"] { background-color: #161b22; }
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────────────────
st.title("📈 MEtrad Trading Dashboard")
st.caption("Algorithmic trading simulation — ML + technical analysis")

# ── Sidebar Controls ────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Simulation Settings")

    symbols_input = st.text_input(
        "Stock Symbol(s)",
        value="AAPL, GOOGL",
        help="Enter comma-separated tickers, e.g. AAPL, GOOGL, MSFT",
    )

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        start_date_input = st.date_input("Start Date", date.today() - timedelta(days=365))
    with col_d2:
        end_date_input = st.date_input("End Date", date.today())

    initial_capital = st.number_input(
        "Initial Capital ($)",
        min_value=1_000,
        max_value=10_000_000,
        value=100_000,
        step=10_000,
    )

    st.divider()

    run_button = st.button("🚀 Run Simulation", use_container_width=True, type="primary")

    st.divider()
    st.info(
        "Configure your **POLYGON_API_KEY** in a `.env` file in the project "
        "root. Get a free key at [polygon.io](https://polygon.io/).",
        icon="🔑",
    )

# ── Input Validation ────────────────────────────────────────────────────────
def _validate_inputs() -> tuple[list[str], bool]:
    """Parse and validate user inputs. Returns (symbols, is_valid)."""
    raw = [s.strip().upper() for s in symbols_input.split(',') if s.strip()]
    if not raw:
        st.error("Please enter at least one stock symbol.")
        return [], False
    if start_date_input >= end_date_input:
        st.error("Start date must be before end date.")
        return raw, False
    if (end_date_input - start_date_input).days < 60:
        st.warning("Short date range — results may not be meaningful (need ≥ 60 days).")
    return raw, True

# ── Main Content ────────────────────────────────────────────────────────────
if run_button:
    symbols, valid = _validate_inputs()
    if valid:
        st.session_state.pop('results', None)  # Clear previous results
        st.session_state.pop('error', None)

        # Real progress bar driven by simulation callbacks
        progress_bar = st.progress(0, text="Starting simulation...")

        def _update_progress(pct: int, msg: str):
            progress_bar.progress(min(pct, 100), text=msg)

        try:
            from simulation_runner import run_simulation

            results = run_simulation(
                symbols,
                start_date_input.strftime("%Y-%m-%d"),
                end_date_input.strftime("%Y-%m-%d"),
                initial_capital=initial_capital,
                progress_callback=_update_progress,
            )

            if results:
                st.session_state.results = results
                progress_bar.progress(100, text="Simulation complete!")
                st.success("Simulation finished successfully!", icon="✅")
            else:
                st.error(
                    "Simulation returned no results. Check that your POLYGON_API_KEY "
                    "is valid and the symbols exist."
                )

        except Exception as exc:
            st.error(f"Simulation failed: {exc}")
            st.session_state['error'] = str(exc)
            import traceback
            with st.expander("Full Error Traceback"):
                st.code(traceback.format_exc())

# ── Results Display ─────────────────────────────────────────────────────────
if 'results' in st.session_state and st.session_state.results:
    results = st.session_state.results
    bot_metrics = results['bot_metrics']
    ml_metrics = results.get('ml_bot_metrics', {})
    ml_class = results.get('ml_classification_metrics', {})

    st.divider()

    # ── Key Performance Metrics ──
    st.header("Key Performance Metrics")
    st.subheader(f"Best Strategy: `{results.get('best_strategy', 'N/A')}`")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Return", f"{bot_metrics['total_return']*100:.2f}%")
    c2.metric("Sharpe Ratio", f"{bot_metrics['sharpe_ratio']:.2f}")
    c3.metric("Max Drawdown", f"{bot_metrics['max_drawdown']*100:.2f}%")
    c4.metric("Win Rate", f"{bot_metrics.get('win_rate', 0)*100:.1f}%")
    c5.metric("Total Trades", f"{bot_metrics['total_trades']}")

    # ── ML Model Metrics ──
    if ml_class:
        st.divider()
        st.header("ML Model Performance")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Accuracy", f"{ml_class.get('accuracy', 0)*100:.1f}%")
        mc2.metric("Precision", f"{ml_class.get('precision', 0)*100:.1f}%")
        mc3.metric("Recall", f"{ml_class.get('recall', 0)*100:.1f}%")
        mc4.metric("F1 Score", f"{ml_class.get('f1', 0)*100:.1f}%")

    # ── Strategy Comparison Table ──
    comparison = results.get('strategy_comparison', {})
    if comparison:
        st.divider()
        st.header("Strategy Comparison")
        import pandas as pd
        comp_rows = []
        for name, m in comparison.items():
            comp_rows.append({
                'Strategy': name,
                'Return (%)': f"{m['total_return']*100:.2f}",
                'Sharpe': f"{m['sharpe_ratio']:.2f}",
                'Max Drawdown (%)': f"{m['max_drawdown']*100:.2f}",
                'Trades': m['total_trades'],
                'Win Rate (%)': f"{m.get('win_rate', 0)*100:.1f}",
            })
        # Also add ML-only strategy
        if ml_metrics:
            comp_rows.append({
                'Strategy': 'ml_only',
                'Return (%)': f"{ml_metrics.get('total_return', 0)*100:.2f}",
                'Sharpe': f"{ml_metrics.get('sharpe_ratio', 0):.2f}",
                'Max Drawdown (%)': f"{ml_metrics.get('max_drawdown', 0)*100:.2f}",
                'Trades': ml_metrics.get('total_trades', 0),
                'Win Rate (%)': f"{ml_metrics.get('win_rate', 0)*100:.1f}",
            })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # ── Visualizations ──
    st.divider()
    st.header("Visualizations")

    from utils.visualization import VisualizationUtils
    visualizer = VisualizationUtils()

    # Per-symbol candlestick charts with trade markers filtered to that symbol
    for symbol in results['test_data']:
        st.subheader(f"📊 {symbol}")

        # Filter trades to this symbol only
        all_trades = results['trading_bot'].trades_history
        symbol_trades = [t for t in all_trades if t.get('symbol') == symbol]

        candlestick_fig = visualizer.plot_trading_performance(
            results['test_data'][symbol],
            symbol_trades,
            title=f'{symbol} — Price & Trade Signals',
        )
        st.plotly_chart(candlestick_fig, use_container_width=True)

    # Portfolio-wide charts
    st.subheader("Portfolio Overview")
    tab1, tab2, tab3 = st.tabs(["Portfolio Value", "Feature Importance", "Returns Distribution"])

    with tab1:
        portfolio_fig = visualizer.plot_portfolio_value(
            results['trading_bot'].trades_history,
        )
        st.plotly_chart(portfolio_fig, use_container_width=True)

    with tab2:
        top_features = results['ml_model'].get_top_features(15)
        if not top_features.empty:
            fi_fig = visualizer.plot_feature_importance(top_features)
            st.plotly_chart(fi_fig, use_container_width=True)
        else:
            st.info("No feature importance data available.")

    with tab3:
        dist_fig = visualizer.plot_returns_distribution(
            results['trading_bot'].trades_history,
        )
        st.plotly_chart(dist_fig, use_container_width=True)

elif 'error' not in st.session_state:
    st.info("Configure settings in the sidebar and click **Run Simulation** to get started.", icon="👈")

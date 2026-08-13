"""
Visualization Utilities
=======================
Plotly-based chart generators for the Streamlit dashboard and CLI reports.

IMPROVEMENTS:
- Added empty-data guards so charts don't crash on no trades.
- Simplified dark template method (no fragile dict popping).
- Portfolio value chart now shows initial capital baseline.
- Returns distribution handles edge cases.
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


class VisualizationUtils:
    """Collection of Plotly chart builders for trading dashboards."""

    # ── Theme ───────────────────────────────────────────────────────────────

    @staticmethod
    def _dark_layout() -> dict:
        """Base layout kwargs for a dark-themed chart."""
        return dict(
            template="plotly_dark",
            paper_bgcolor="#0E1117",
            plot_bgcolor="#1a1c23",
            font_color="#c9d1d9",
            margin=dict(l=50, r=30, t=50, b=40),
        )

    # ── Feature Importance ──────────────────────────────────────────────────

    def plot_feature_importance(self, feature_importance: pd.DataFrame,
                                 title: str = 'Feature Importance') -> go.Figure:
        fig = go.Figure()
        if feature_importance.empty:
            fig.update_layout(title="No feature importance data", **self._dark_layout())
            return fig

        fig.add_trace(go.Bar(
            x=feature_importance['importance'],
            y=feature_importance['feature'],
            orientation='h',
            marker_color='#58a6ff',
        ))
        fig.update_layout(
            title=title,
            xaxis_title='Importance',
            yaxis_title='Feature',
            yaxis=dict(autorange="reversed"),
            **self._dark_layout(),
        )
        return fig

    # ── Candlestick + Trade Signals ─────────────────────────────────────────

    def plot_trading_performance(self, price_data: pd.DataFrame,
                                  trades_history=None,
                                  title: str = 'Trading Performance') -> go.Figure:
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            vertical_spacing=0.05, row_heights=[0.8, 0.2],
        )

        if price_data.empty:
            fig.update_layout(title="No price data", **self._dark_layout())
            return fig

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=price_data.index,
            open=price_data['open'], high=price_data['high'],
            low=price_data['low'], close=price_data['close'],
            name='Price',
        ), row=1, col=1)

        # Trade markers
        if trades_history:
            trades_df = pd.DataFrame(trades_history)
            if not trades_df.empty and 'timestamp' in trades_df.columns:
                trades_df['timestamp'] = pd.to_datetime(trades_df['timestamp'])
                buys = trades_df[trades_df['action'] == 'BUY']
                sells = trades_df[trades_df['action'] == 'SELL']

                if not buys.empty:
                    fig.add_trace(go.Scatter(
                        x=buys['timestamp'], y=buys['price'],
                        mode='markers', marker_symbol='triangle-up',
                        marker=dict(color='#26A69A', size=11, line=dict(width=1, color='white')),
                        name='Buy',
                    ), row=1, col=1)

                if not sells.empty:
                    fig.add_trace(go.Scatter(
                        x=sells['timestamp'], y=sells['price'],
                        mode='markers', marker_symbol='triangle-down',
                        marker=dict(color='#EF5350', size=11, line=dict(width=1, color='white')),
                        name='Sell',
                    ), row=1, col=1)

        # Volume bars
        fig.add_trace(go.Bar(
            x=price_data.index, y=price_data['volume'],
            name='Volume', marker_color='rgba(106, 76, 147, 0.6)',
        ), row=2, col=1)

        fig.update_layout(
            title=title,
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            **self._dark_layout(),
        )
        fig.update_xaxes(showticklabels=False, row=1, col=1)
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        return fig

    # ── Portfolio Value ────────────────────────────────────────────────────

    def plot_portfolio_value(self, trades_history, title: str = 'Portfolio Value Over Time') -> go.Figure:
        fig = go.Figure()
        if not trades_history:
            fig.update_layout(title="No trades yet", **self._dark_layout())
            return fig

        trades_df = pd.DataFrame(trades_history)
        if 'timestamp' not in trades_df.columns or 'capital' not in trades_df.columns:
            fig.update_layout(title="Incomplete trade data", **self._dark_layout())
            return fig

        trades_df['timestamp'] = pd.to_datetime(trades_df['timestamp'])

        fig.add_trace(go.Scatter(
            x=trades_df['timestamp'], y=trades_df['capital'],
            mode='lines', line=dict(color='#58a6ff', width=2),
            name='Portfolio Value',
            fill='tozeroy', fillcolor='rgba(88, 166, 255, 0.08)',
        ))

        # Initial capital baseline
        fig.add_hline(
            y=trades_df['capital'].iloc[0],
            line_dash="dash", line_color="rgba(255,255,255,0.3)",
            annotation_text="Initial Capital",
        )

        fig.update_layout(
            title=title,
            xaxis_title='Date',
            yaxis_title='Value ($)',
            **self._dark_layout(),
        )
        return fig

    # ── Returns Distribution ────────────────────────────────────────────────

    def plot_returns_distribution(self, trades_history, title: str = 'Returns Distribution') -> go.Figure:
        fig = go.Figure()
        if not trades_history:
            fig.update_layout(title="No trades yet", **self._dark_layout())
            return fig

        trades_df = pd.DataFrame(trades_history)
        if 'capital' not in trades_df.columns or len(trades_df) < 2:
            fig.update_layout(title="Not enough data", **self._dark_layout())
            return fig

        returns = trades_df['capital'].pct_change().dropna()
        if returns.empty:
            fig.update_layout(title="No return data", **self._dark_layout())
            return fig

        fig.add_trace(go.Histogram(
            x=returns, nbinsx=40, name='Returns',
            marker_color='#58a6ff', opacity=0.75,
        ))

        # Mean line
        fig.add_vline(
            x=returns.mean(),
            line_dash="dash", line_color="#f0883e",
            annotation_text=f"Mean: {returns.mean()*100:.3f}%",
        )

        fig.update_layout(
            title=title,
            xaxis_title='Return (%)',
            yaxis_title='Frequency',
            **self._dark_layout(),
        )
        return fig

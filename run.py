"""
CLI Runner
==========
Run the full simulation from the command line with default config.py settings.
Usage:  python run.py
"""

from simulation_runner import run_simulation
from config import TRADING_SYMBOLS, TRAINING_START_DATE, TEST_END_DATE, INITIAL_CAPITAL


def main():
    results = run_simulation(TRADING_SYMBOLS, TRAINING_START_DATE, TEST_END_DATE)

    if not results:
        print("\nSimulation returned no results. Check your API key and dates.")
        return

    ml_metrics = results['ml_bot_metrics']
    bot_metrics = results['bot_metrics']
    ml_class = results.get('ml_classification_metrics', {})

    print("\n" + "=" * 60)
    print("  FINAL RESULTS")
    print("=" * 60)

    print("\n── ML Model Classification ──")
    print(f"  Accuracy:  {ml_class.get('accuracy', 0)*100:.1f}%")
    print(f"  Precision: {ml_class.get('precision', 0)*100:.1f}%")
    print(f"  Recall:    {ml_class.get('recall', 0)*100:.1f}%")
    print(f"  F1 Score:  {ml_class.get('f1', 0)*100:.1f}%")

    print("\n── ML-Only Strategy ──")
    print(f"  Total Return:  {ml_metrics['total_return']*100:.2f}%")
    print(f"  Sharpe Ratio:  {ml_metrics['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown:  {ml_metrics['max_drawdown']*100:.2f}%")
    print(f"  Final Capital: ${ml_metrics['final_capital']:,.2f}")

    print(f"\n── Best Rule-Based Strategy: {results['best_strategy']} ──")
    print(f"  Total Return:  {bot_metrics['total_return']*100:.2f}%")
    print(f"  Sharpe Ratio:  {bot_metrics['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown:  {bot_metrics['max_drawdown']*100:.2f}%")
    print(f"  Win Rate:      {bot_metrics.get('win_rate', 0)*100:.1f}%")
    print(f"  Total Trades:  {bot_metrics['total_trades']}")
    print(f"  Commissions:   ${bot_metrics.get('total_commissions', 0):,.2f}")
    print(f"  Initial:       ${INITIAL_CAPITAL:,.2f}")
    print(f"  Final Capital: ${bot_metrics['final_capital']:,.2f}")

    # Strategy comparison
    comparison = results.get('strategy_comparison', {})
    if comparison:
        print("\n── Strategy Comparison ──")
        print(f"  {'Strategy':<20} {'Return':>8} {'Sharpe':>8} {'Drawdown':>10} {'Trades':>7}")
        print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*10} {'-'*7}")
        for name, m in comparison.items():
            marker = " ★" if name == results['best_strategy'] else ""
            print(
                f"  {name:<20} {m['total_return']*100:>7.2f}% "
                f"{m['sharpe_ratio']:>8.2f} "
                f"{m['max_drawdown']*100:>9.2f}% "
                f"{m['total_trades']:>7}{marker}"
            )

    print()


if __name__ == "__main__":
    main()

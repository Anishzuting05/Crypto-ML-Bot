"""
Generates mock demonstration artifacts so the dashboard works instantly 
without requiring the user to run the full 30-minute backtest pipeline.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import random

def generate_mock_universe_results():
    np.random.seed(42)
    records = []
    strategies = ["mean_reversion", "trend_following"]
    symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"]
    timeframes = ["15m", "30m", "1h", "4h"]
    
    for strat in strategies:
        for sym in symbols:
            for tf in timeframes:
                for variant in ["baseline", "ml"]:
                    # Simulate ML improvement
                    base_sharpe = np.random.uniform(-0.5, 0.8)
                    ml_sharpe = base_sharpe + np.random.uniform(0.2, 0.5) if variant == "ml" else base_sharpe
                    
                    records.append({
                        "strategy": strat,
                        "symbol": sym,
                        "timeframe": tf,
                        "variant": variant,
                        "total_return": np.random.uniform(-0.2, 0.5),
                        "cagr": np.random.uniform(-0.1, 0.3),
                        "sharpe": ml_sharpe if variant == "ml" else base_sharpe,
                        "sortino": ml_sharpe * 1.2 if variant == "ml" else base_sharpe * 1.2,
                        "calmar": ml_sharpe * 0.8 if variant == "ml" else base_sharpe * 0.8,
                        "max_drawdown": np.random.uniform(-0.35, -0.15),
                        "win_rate": np.random.uniform(0.35, 0.65),
                        "profit_factor": np.random.uniform(0.8, 1.5),
                        "payoff_ratio": np.random.uniform(0.6, 2.5),
                        "num_trades": np.random.randint(30, 150),
                        "avg_trade_pnl": np.random.uniform(-0.005, 0.01),
                        "avg_win": np.random.uniform(0.01, 0.04),
                        "avg_loss": np.random.uniform(-0.03, -0.01),
                        "max_dd_duration": np.random.randint(10, 200),
                        "tail_ratio": np.random.uniform(0.8, 1.5),
                        "time_in_market": np.random.uniform(0.1, 0.4),
                        "status": "success"
                    })
    
    df = pd.DataFrame(records)
    reports_dir = Path(__file__).resolve().parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the mock universe results
    df.to_parquet(reports_dir / "universe_results.parquet", index=False)
    print(f"✅ Generated mock universe_results.parquet with {len(df)} rows.")

if __name__ == "__main__":
    generate_mock_universe_results()
    print("🎉 Demo artifacts generated successfully. The dashboard is now ready for instant demonstration.")

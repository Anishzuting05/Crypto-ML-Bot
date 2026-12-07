from pathlib import Path
import pandas as pd
from src.data.fetcher import get_historical_data
from src.features.engineer import build_features
from src.strategy.mean_reversion import MeanReversionStrategy
from src.backtest.engine import Backtester
from src.logger import logger

def run_baseline_backtest():
    logger.info("Starting baseline strategy backtest...")
    proc_dir = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    feat_path = proc_dir / "features_BTCUSDT_1h.parquet"

    if feat_path.exists():
        df_features = pd.read_parquet(feat_path)
    else:
        df_raw = get_historical_data()
        df_features = build_features(df_raw)

    strategy = MeanReversionStrategy(z_entry=-2.0, z_exit=0.0)
    df_signals = strategy.generate_signals(df_features)

    backtester = Backtester(fee_rate=0.001, slippage=0.0005)
    result = backtester.run(df_signals)

    equity_df = pd.DataFrame(result.equity_curve)
    equity_df.to_parquet(proc_dir / "baseline_equity.parquet")
    result.trades.to_parquet(proc_dir / "baseline_trades.parquet")

    print("\n=========================================")
    print("        BASELINE STRATEGY METRICS        ")
    print("=========================================")
    for k, v in result.metrics.items():
        if isinstance(v, float):
            print(f"  {k:<20}: {v:>12.4f}")
        else:
            print(f"  {k:<20}: {v:>12}")
    print("=========================================\n")

    logger.info(f"Baseline backtest completed. Saved equity and trades to {proc_dir}")

if __name__ == "__main__":
    run_baseline_backtest()

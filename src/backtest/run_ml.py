from pathlib import Path
import pandas as pd
from src.data.fetcher import get_historical_data
from src.features.engineer import build_features
from src.ml.meta_model import walk_forward_eval
from src.ml.regime import detect_regimes
from src.ml.vol_model import train_vol_model
from src.strategy.mean_reversion import MeanReversionStrategy
from src.strategy.ml_filtered import apply_ml_filter
from src.backtest.engine import Backtester
from src.backtest.metrics import calculate_metrics
from src.logger import logger

def run_ml_backtest():
    logger.info("Starting ML-filtered strategy backtest...")
    proc_dir = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    feat_path = proc_dir / "features_BTCUSDT_1h.parquet"
    if feat_path.exists():
        df_features = pd.read_parquet(feat_path)
    else:
        df_raw = get_historical_data()
        df_features = build_features(df_raw)

    # Generate baseline signals & run baseline backtest for comparison
    base_strat = MeanReversionStrategy(z_entry=-2.0, z_exit=0.0)
    df_base_signals = base_strat.generate_signals(df_features)
    backtester = Backtester(fee_rate=0.001, slippage=0.0005)
    df_probs = walk_forward_eval(df_base_signals, n_splits=5)
    oos_mask = df_probs["oos_mask"]

    base_result = backtester.run(df_base_signals.loc[oos_mask])

    df_regimes = detect_regimes(df_features)
    df_ml_signals = apply_ml_filter(
        df_features,
        df_probs,
        threshold=0.55,
        df_regimes=df_regimes
    )

    ml_result = backtester.run(df_ml_signals.loc[oos_mask])

    # Save outputs
    pd.DataFrame(ml_result.equity_curve).to_parquet(proc_dir / "ml_equity.parquet")
    ml_result.trades.to_parquet(proc_dir / "ml_trades.parquet")

    # Save baseline outputs if not present
    pd.DataFrame(base_result.equity_curve).to_parquet(proc_dir / "baseline_equity.parquet")
    base_result.trades.to_parquet(proc_dir / "baseline_trades.parquet")

    print("\n===================================================================")
    print("               STRATEGY COMPARISON: BASELINE vs ML                ")
    print("===================================================================")
    print(f"{'Metric':<22} | {'Baseline':<18} | {'ML-Filtered':<18}")
    print("-" * 67)
    
    all_keys = list(base_result.metrics.keys())
    for k in all_keys:
        v_base = base_result.metrics[k]
        v_ml = ml_result.metrics[k]
        str_base = f"{v_base:>18.4f}" if isinstance(v_base, float) else f"{v_base:>18}"
        str_ml = f"{v_ml:>18.4f}" if isinstance(v_ml, float) else f"{v_ml:>18}"
        print(f"{k:<22} | {str_base} | {str_ml}")
    print("===================================================================\n")

    logger.info(f"ML backtest completed. Saved ML equity and trades to {proc_dir}")

if __name__ == "__main__":
    run_ml_backtest()

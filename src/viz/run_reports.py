from pathlib import Path
import joblib
import pandas as pd
from src.data.fetcher import get_historical_data
from src.features.engineer import build_features
from src.ml.meta_model import walk_forward_eval
from src.ml.regime import detect_regimes
from src.strategy.mean_reversion import MeanReversionStrategy
from src.viz.charts import (
    plot_equity,
    plot_drawdown,
    plot_trades_on_price,
    plot_probability,
    plot_regimes,
    plot_feature_importance,
)
from src.viz.heatmap import (
    plot_sharpe_heatmap,
    plot_sharpe_delta_heatmap,
)
from src.viz.metrics_table import plot_metrics_table
from src.backtest.run_universe import run_universe_backtest
from src.logger import logger

def run_all_reports():
    logger.info("Generating all visualization reports...")
    proc_dir = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
    reports_dir = Path(__file__).resolve().parent.parent.parent / "reports"
    models_dir = Path(__file__).resolve().parent.parent.parent / "models"

    from src.data.partitions import get_partition_path
    parts = [
        pd.read_parquet(get_partition_path("BTC/USDT", "1h", y, "processed"))
        for y in range(2018, 2024)
        if get_partition_path("BTC/USDT", "1h", y, "processed").exists()
    ]
    df_features = pd.concat(parts).sort_index() if parts else pd.DataFrame()

    if not df_features.empty:
        base_eq_path = proc_dir / "baseline_equity.parquet"
        if base_eq_path.exists():
            base_eq = pd.read_parquet(base_eq_path)["equity"]
        else:
            base_eq = pd.Series(1.0, index=df_features.index)

        ml_eq_path = proc_dir / "ml_equity.parquet"
        if ml_eq_path.exists():
            ml_eq = pd.read_parquet(ml_eq_path)["equity"]
        else:
            ml_eq = base_eq

        base_trades_path = proc_dir / "baseline_trades.parquet"
        if base_trades_path.exists():
            base_trades = pd.read_parquet(base_trades_path)
        else:
            base_trades = pd.DataFrame()

        base_strat = MeanReversionStrategy()
        df_base = base_strat.generate_signals(df_features)
        df_probs = walk_forward_eval(df_base)
        df_regimes = detect_regimes(df_features)

        df_full = df_features.copy()
        df_full["prob"] = df_probs["prob"] if "prob" in df_probs.columns else 0.0
        df_full["regime"] = df_regimes["regime"] if "regime" in df_regimes.columns else "mid_vol"

        plot_equity(base_eq, ml_eq)
        plot_drawdown(ml_eq)
        plot_trades_on_price(df_full, base_trades)
        plot_probability(df_full)
        plot_regimes(df_full)

        model_path = models_dir / "meta_model.joblib"
        if model_path.exists():
            pipe = joblib.load(model_path)
            plot_feature_importance(pipe)
    else:
        logger.warning("No processed partition features found for BTC/USDT 1h. Skipping single-asset charts.")

    # Multi-asset multi-timeframe Heatmaps
    uni_res_path = reports_dir / "universe_results.parquet"
    if uni_res_path.exists():
        results_df = pd.read_parquet(uni_res_path)
    else:
        results_df = run_universe_backtest()

    for strat in ["mean_reversion", "trend_following"]:
        plot_sharpe_heatmap(results_df, variant="baseline", strategy=strat)
        plot_sharpe_heatmap(results_df, variant="ml", strategy=strat)
        plot_sharpe_delta_heatmap(results_df, strategy=strat)

    plot_metrics_table(results_df, top_n=15)

    logger.info("All HTML reports successfully generated in reports/")

if __name__ == "__main__":
    run_all_reports()

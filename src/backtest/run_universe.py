from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Dict, Any

from src.config import MAJOR_PAIRS, TIMEFRAMES_PHASE_1, STRATEGIES, DATA_START, DATA_END
from src.data.partitions import get_partition_path
from src.features.engineer import build_features
from src.ml.meta_model import walk_forward_eval
from src.ml.regime import detect_regimes
from src.strategy.mean_reversion import MeanReversionStrategy
from src.strategy.trend_following import TrendFollowingStrategy
from src.strategy.ml_filtered import apply_ml_filter
from src.backtest.engine import Backtester
from src.backtest.metrics import timeframe_to_hours
from src.logger import logger

def run_universe_backtest(
    pairs: List[str] = MAJOR_PAIRS,
    timeframes: List[str] = TIMEFRAMES_PHASE_1,
    start_year: int = int(DATA_START[:4]),
    end_year: int = int(DATA_END[:4])
) -> pd.DataFrame:
    logger.info("Starting universe backtesting pipeline across strategies, pairs, and timeframes...")
    years = list(range(start_year, end_year + 1))

    reports_dir = Path(__file__).resolve().parent.parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []

    for strategy_name in STRATEGIES:
        for symbol in pairs:
            for tf in timeframes:
                tf_hours = timeframe_to_hours(tf)
                # Load all processed partitions for this combo
                dfs = []
                for y in years:
                    p = get_partition_path(symbol, tf, y, "processed")
                    if p.exists():
                        try:
                            dfs.append(pd.read_parquet(p))
                        except Exception as e:
                            logger.warning(f"Failed to load partition {p}: {e}")

                if not dfs:
                    # If no processed data, try raw partitions
                    for y in years:
                        p_raw = get_partition_path(symbol, tf, y, "raw")
                        if p_raw.exists():
                            try:
                                df_r = pd.read_parquet(p_raw)
                                if len(df_r) > 0:
                                    dfs.append(build_features(df_r))
                            except Exception as e:
                                logger.warning(f"Failed to build features from raw {p_raw}: {e}")

                df_combo = pd.concat(dfs).sort_index() if dfs else pd.DataFrame()
                df_combo = df_combo[~df_combo.index.duplicated(keep="first")]

                # Guard: check candle count (< 100)
                if len(df_combo) < 100:
                    logger.warning(f"Skipping combo {strategy_name} {symbol} ({tf}): Insufficient candles ({len(df_combo)} < 100)")
                    for variant in ["baseline", "ml"]:
                        records.append(
                            {
                                "strategy": strategy_name,
                                "symbol": symbol,
                                "timeframe": tf,
                                "variant": variant,
                                "total_return": np.nan,
                                "cagr": np.nan,
                                "sharpe": np.nan,
                                "sortino": np.nan,
                                "calmar": np.nan,
                                "max_drawdown": np.nan,
                                "win_rate": np.nan,
                                "profit_factor": np.nan,
                                "payoff_ratio": np.nan,
                                "num_trades": np.nan,
                                "avg_trade_pnl": np.nan,
                                "avg_win": np.nan,
                                "avg_loss": np.nan,
                                "max_dd_duration": np.nan,
                                "tail_ratio": np.nan,
                                "time_in_market": np.nan,
                                "status": f"insufficient_data ({len(df_combo)} candles)",
                            }
                        )
                    continue

                # Isolated per-combo execution
                try:
                    if strategy_name == "mean_reversion":
                        strat = MeanReversionStrategy(z_entry=-2.0, z_exit=0.0)
                        df_signals = strat.generate_signals(df_combo)
                        base_entry_series = None
                        exit_override = None
                    elif strategy_name == "trend_following":
                        strat = TrendFollowingStrategy(entry_window=20, exit_window=10)
                        df_signals = strat.generate_signals(df_combo)
                        base_entry_series = df_signals["entry_long"]
                        exit_override = df_signals["exit_long"]
                    else:
                        raise ValueError(f"Unknown strategy: {strategy_name}")

                    backtester = Backtester(fee_rate=0.001, slippage=0.0005, timeframe_hours=tf_hours)

                    # 1. Get OOS mask
                    df_probs = walk_forward_eval(df_signals, n_splits=3, save_model=False)
                    oos_mask = df_probs["oos_mask"]

                    # 2. Run baseline ONLY on OOS data
                    res_base = backtester.run(df_signals.loc[oos_mask])

                    num_b_trades = res_base.metrics.get("num_trades", 0)
                    if num_b_trades == 0:
                        records.append(
                            {
                                "strategy": strategy_name,
                                "symbol": symbol,
                                "timeframe": tf,
                                "variant": "baseline",
                                "total_return": np.nan,
                                "cagr": np.nan,
                                "sharpe": np.nan,
                                "sortino": np.nan,
                                "calmar": np.nan,
                                "max_drawdown": np.nan,
                                "win_rate": np.nan,
                                "profit_factor": np.nan,
                                "payoff_ratio": np.nan,
                                "num_trades": 0,
                                "avg_trade_pnl": np.nan,
                                "avg_win": np.nan,
                                "avg_loss": np.nan,
                                "max_dd_duration": np.nan,
                                "tail_ratio": np.nan,
                                "time_in_market": np.nan,
                                "status": "zero_trades",
                            }
                        )
                    else:
                        records.append(
                            {
                                "strategy": strategy_name,
                                "symbol": symbol,
                                "timeframe": tf,
                                "variant": "baseline",
                                "total_return": res_base.metrics.get("total_return", np.nan),
                                "cagr": res_base.metrics.get("cagr", np.nan),
                                "sharpe": res_base.metrics.get("sharpe", np.nan),
                                "sortino": res_base.metrics.get("sortino", np.nan),
                                "calmar": res_base.metrics.get("calmar", np.nan),
                                "max_drawdown": res_base.metrics.get("max_drawdown", np.nan),
                                "win_rate": res_base.metrics.get("win_rate", np.nan),
                                "profit_factor": res_base.metrics.get("profit_factor", np.nan),
                                "payoff_ratio": res_base.metrics.get("payoff_ratio", np.nan),
                                "num_trades": num_b_trades,
                                "avg_trade_pnl": res_base.metrics.get("avg_trade_pnl", np.nan),
                                "avg_win": res_base.metrics.get("avg_win", np.nan),
                                "avg_loss": res_base.metrics.get("avg_loss", np.nan),
                                "max_dd_duration": res_base.metrics.get("max_dd_duration", np.nan),
                                "tail_ratio": res_base.metrics.get("tail_ratio", np.nan),
                                "time_in_market": res_base.metrics.get("time_in_market", np.nan),
                                "status": "success",
                            }
                        )

                    # 3. Run ML ONLY on OOS data
                    df_regimes = detect_regimes(df_combo)
                    df_ml = apply_ml_filter(
                        df_combo,
                        df_probs,
                        threshold=0.55,
                        df_regimes=df_regimes,
                        base_entry=base_entry_series,
                        exit_override=exit_override,
                    )
                    res_ml = backtester.run(df_ml.loc[oos_mask])

                    num_ml_trades = res_ml.metrics.get("num_trades", 0)
                    if num_ml_trades == 0:
                        records.append(
                            {
                                "strategy": strategy_name,
                                "symbol": symbol,
                                "timeframe": tf,
                                "variant": "ml",
                                "total_return": np.nan,
                                "cagr": np.nan,
                                "sharpe": np.nan,
                                "sortino": np.nan,
                                "calmar": np.nan,
                                "max_drawdown": np.nan,
                                "win_rate": np.nan,
                                "profit_factor": np.nan,
                                "payoff_ratio": np.nan,
                                "num_trades": 0,
                                "avg_trade_pnl": np.nan,
                                "avg_win": np.nan,
                                "avg_loss": np.nan,
                                "max_dd_duration": np.nan,
                                "tail_ratio": np.nan,
                                "time_in_market": np.nan,
                                "status": "zero_ml_trades",
                            }
                        )
                    else:
                        records.append(
                            {
                                "strategy": strategy_name,
                                "symbol": symbol,
                                "timeframe": tf,
                                "variant": "ml",
                                "total_return": res_ml.metrics.get("total_return", np.nan),
                                "cagr": res_ml.metrics.get("cagr", np.nan),
                                "sharpe": res_ml.metrics.get("sharpe", np.nan),
                                "sortino": res_ml.metrics.get("sortino", np.nan),
                                "calmar": res_ml.metrics.get("calmar", np.nan),
                                "max_drawdown": res_ml.metrics.get("max_drawdown", np.nan),
                                "win_rate": res_ml.metrics.get("win_rate", np.nan),
                                "profit_factor": res_ml.metrics.get("profit_factor", np.nan),
                                "payoff_ratio": res_ml.metrics.get("payoff_ratio", np.nan),
                                "num_trades": num_ml_trades,
                                "avg_trade_pnl": res_ml.metrics.get("avg_trade_pnl", np.nan),
                                "avg_win": res_ml.metrics.get("avg_win", np.nan),
                                "avg_loss": res_ml.metrics.get("avg_loss", np.nan),
                                "max_dd_duration": res_ml.metrics.get("max_dd_duration", np.nan),
                                "tail_ratio": res_ml.metrics.get("tail_ratio", np.nan),
                                "time_in_market": res_ml.metrics.get("time_in_market", np.nan),
                                "status": "success",
                            }
                        )

                except Exception as e:
                    logger.error(f"Error backtesting combo {strategy_name} {symbol} ({tf}): {e}")
                    for variant in ["baseline", "ml"]:
                        records.append(
                            {
                                "strategy": strategy_name,
                                "symbol": symbol,
                                "timeframe": tf,
                                "variant": variant,
                                "total_return": np.nan,
                                "cagr": np.nan,
                                "sharpe": np.nan,
                                "sortino": np.nan,
                                "calmar": np.nan,
                                "max_drawdown": np.nan,
                                "win_rate": np.nan,
                                "profit_factor": np.nan,
                                "payoff_ratio": np.nan,
                                "num_trades": np.nan,
                                "avg_trade_pnl": np.nan,
                                "avg_win": np.nan,
                                "avg_loss": np.nan,
                                "max_dd_duration": np.nan,
                                "tail_ratio": np.nan,
                                "time_in_market": np.nan,
                                "status": str(e),
                            }
                        )

    results_df = pd.DataFrame(records)
    results_df.to_parquet(reports_dir / "universe_results.parquet")
    logger.info(f"Saved universe backtest results to {reports_dir / 'universe_results.parquet'}")

    # Print pivot tables per strategy, variant, and metric (sharpe, sortino, calmar)
    for strat in STRATEGIES:
        for var in ["baseline", "ml"]:
            sub_df = results_df[
                (results_df["strategy"] == strat) &
                (results_df["variant"] == var)
            ]
            if sub_df.empty:
                continue
            for metric in ["sharpe", "sortino", "calmar"]:
                print(f"\n{var.upper()} {metric.upper()} — {strat}")
                print("===================================================================")
                pivot = sub_df.pivot(
                    index="symbol", columns="timeframe", values=metric
                )
                print(pivot.to_string())
                print("===================================================================\n")

    return results_df

if __name__ == "__main__":
    run_universe_backtest()

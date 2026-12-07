import argparse
import sys
import time
from pathlib import Path
import pandas as pd
from src.config import get_settings
from src.data.fetcher import get_historical_data
from src.features.engineer import build_features
from src.ml.meta_model import walk_forward_eval
from src.ml.vol_model import predict_vol
from src.ml.regime import detect_regimes
from src.strategy.mean_reversion import MeanReversionStrategy
from src.strategy.ml_filtered import apply_ml_filter
from src.risk.manager import RiskManager
from src.execution.trader import Trader
from src.logger import logger

def run_single_pass():
    logger.info("Executing single-pass paper trading iteration (--once)...")
    settings = get_settings()

    df_raw = get_historical_data(symbol=settings.symbol, timeframe=settings.timeframe)
    df_features = build_features(df_raw)

    base_strat = MeanReversionStrategy(z_entry=-2.0, z_exit=0.0)
    df_base = base_strat.generate_signals(df_features)

    df_probs = walk_forward_eval(df_base, n_splits=3)
    df_regimes = detect_regimes(df_features)
    pred_vols = predict_vol(df_features)

    df_signals = apply_ml_filter(df_features, df_probs, threshold=0.55, df_regimes=df_regimes)

    latest_bar = df_signals.iloc[-1]
    latest_time = df_signals.index[-1]
    latest_close = latest_bar["close"]
    latest_z = latest_bar["z"]
    latest_prob = df_probs.loc[latest_time, "prob"] if "prob" in df_probs.columns else 0.0
    latest_regime = df_regimes.loc[latest_time, "regime"] if "regime" in df_regimes.columns else "mid_vol"
    latest_vol = pred_vols.loc[latest_time] if latest_time in pred_vols.index else 0.01

    risk_mgr = RiskManager()
    trader = Trader(risk_manager=risk_mgr, paper=True)

    print("\n=======================================================")
    print("           PAPER LOOP SINGLE-PASS DECISION            ")
    print("=======================================================")
    print(f"  Timestamp    : {latest_time}")
    print(f"  Symbol       : {settings.symbol}")
    print(f"  Close Price  : {latest_close:.2f}")
    print(f"  Z-Score      : {latest_z:.4f}")
    print(f"  ML Prob      : {latest_prob:.4f}")
    print(f"  Regime       : {latest_regime}")
    print(f"  Pred Vol     : {latest_vol:.4f}")

    if latest_bar["entry_long"]:
        amount = risk_mgr.size_position(trader.equity, latest_close, latest_vol)
        print(f"  DECISION     : BUY SIGNAL TRIGGERED -> Sizing position: {amount:.4f}")
        res = trader.execute(settings.symbol, "buy", latest_close, amount, timestamp=latest_time)
        print(f"  Trade Status : {res.get('status')}")
    elif latest_bar["exit_long"]:
        print("  DECISION     : SELL SIGNAL TRIGGERED -> Closing position")
        res = trader.execute(settings.symbol, "sell", latest_close, 0.0, timestamp=latest_time)
        print(f"  Trade Status : {res.get('status')}")
    else:
        print("  DECISION     : HOLD / NO ACTION")
    print("=======================================================\n")

def run_loop():
    logger.info("Starting continuous paper loop (Ctrl+C to stop)...")
    settings = get_settings()
    risk_mgr = RiskManager()
    trader = Trader(risk_manager=risk_mgr, paper=True)

    while True:
        try:
            df_raw = get_historical_data(symbol=settings.symbol, timeframe=settings.timeframe)
            df_features = build_features(df_raw)
            base_strat = MeanReversionStrategy()
            df_base = base_strat.generate_signals(df_features)
            df_probs = walk_forward_eval(df_base, n_splits=3)
            df_regimes = detect_regimes(df_features)
            pred_vols = predict_vol(df_features)

            df_signals = apply_ml_filter(df_features, df_probs, threshold=0.55, df_regimes=df_regimes)
            latest = df_signals.iloc[-1]
            t = df_signals.index[-1]
            px = latest["close"]
            v = pred_vols.loc[t] if t in pred_vols.index else 0.01

            if latest["entry_long"] and trader.open_position is None:
                qty = risk_mgr.size_position(trader.equity, px, v)
                trader.execute(settings.symbol, "buy", px, qty, timestamp=t)
            elif latest["exit_long"] and trader.open_position is not None:
                trader.execute(settings.symbol, "sell", px, 0.0, timestamp=t)

            time.sleep(60)
        except KeyboardInterrupt:
            logger.info("Received KeyboardInterrupt. Shutting down paper loop safely.")
            break
        except Exception as e:
            logger.error(f"Error in paper loop iteration: {e}")
            time.sleep(10)

def main():
    parser = argparse.ArgumentParser(description="Crypto ML Bot Paper Execution Loop")
    parser.add_argument("--once", action="store_true", help="Run a single iteration and exit")
    args = parser.parse_args()

    if args.once:
        run_single_pass()
    else:
        run_loop()

if __name__ == "__main__":
    main()

from pathlib import Path
import numpy as np
import pandas as pd
import ta
from src.logger import logger
from src.data.fetcher import get_historical_data

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df_feat = df.copy()

    df_feat["ret"] = np.log(df_feat["close"] / df_feat["close"].shift(1))
    df_feat["sma_24"] = df_feat["close"].rolling(24).mean()
    df_feat["std_24"] = df_feat["close"].rolling(24).std()

    # Avoid division by zero
    std_safe = df_feat["std_24"].replace(0, np.nan)
    df_feat["z"] = (df_feat["close"] - df_feat["sma_24"]) / std_safe

    df_feat["rsi_14"] = ta.momentum.rsi(close=df_feat["close"], window=14)
    df_feat["vol_24"] = df_feat["ret"].rolling(24).std()

    vol_mean_24 = df_feat["volume"].rolling(24).mean()
    vol_std_24 = df_feat["volume"].rolling(24).std().replace(0, np.nan)
    df_feat["volume_z"] = (df_feat["volume"] - vol_mean_24) / vol_std_24

    df_feat["hour"] = df_feat.index.hour

    df_feat["donchian_upper_20"] = df_feat["high"].rolling(20).max().shift(1)
    df_feat["donchian_lower_10"] = df_feat["low"].rolling(10).min().shift(1)
    df_feat["atr_14"] = (
        (df_feat["high"] - df_feat["low"]).rolling(14).mean()
    )

    df_feat = df_feat.dropna()
    return df_feat

if __name__ == "__main__":
    raw_file = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "synthetic_BTCUSDT_1h.parquet"
    if raw_file.exists():
        df_raw = pd.read_parquet(raw_file)
    else:
        df_raw = get_historical_data()

    df_features = build_features(df_raw)
    proc_dir = Path(__file__).resolve().parent.parent.parent / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_path = proc_dir / "features_BTCUSDT_1h.parquet"
    df_features.to_parquet(out_path)
    logger.info(f"Engineered features built and saved to {out_path} ({len(df_features)} rows)")

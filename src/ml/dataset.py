import pandas as pd
from typing import Tuple, List

FEATURE_COLS: List[str] = ["z", "rsi_14", "vol_24", "volume_z", "hour", "ret"]

def build_meta_dataset(
    df: pd.DataFrame,
    horizon: int = 4,
    fee: float = 0.001,
    slippage: float = 0.0005
) -> Tuple[pd.DataFrame, pd.Series]:
    df_meta = df.copy()

    future_ret = df_meta["close"].shift(-horizon) / df_meta["close"] - 1.0
    cost_threshold = (fee + slippage) * 2.0
    df_meta["label"] = (future_ret > cost_threshold).astype(int)

    if "entry_long" in df_meta.columns:
        df_entry = df_meta[df_meta["entry_long"]].copy()
    else:
        df_entry = df_meta[df_meta["z"] < -2.0].copy()

    df_entry = df_entry.dropna(subset=FEATURE_COLS + ["label"])

    X = df_entry[FEATURE_COLS]
    y = df_entry["label"]

    return X, y

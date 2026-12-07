from typing import Optional
import numpy as np
import pandas as pd

def apply_ml_filter(
    df_features: pd.DataFrame,
    df_probs: pd.DataFrame,
    threshold: float = 0.55,
    df_regimes: Optional[pd.DataFrame] = None,
    base_entry: Optional[pd.Series] = None,
    exit_override: Optional[pd.Series] = None,
    z_entry: float = -2.0,
    z_exit: float = 0.0
) -> pd.DataFrame:
    df_sig = df_features.copy()

    if "prob" in df_probs.columns:
        probs = df_probs["prob"]
    else:
        probs = pd.Series(0.0, index=df_features.index)

    if base_entry is None:
        base_entry = df_sig["z"] < z_entry
    ml_pass = probs > threshold

    if df_regimes is not None and "regime" in df_regimes.columns:
        regime_pass = df_regimes["regime"] != "high_vol"
    elif "regime" in df_sig.columns:
        regime_pass = df_sig["regime"] != "high_vol"
    else:
        regime_pass = True

    entry_long = base_entry & ml_pass & regime_pass
    if exit_override is None:
        exit_long = df_sig["z"] > z_exit
    else:
        exit_long = exit_override

    df_sig["entry_long"] = entry_long.astype(bool)
    df_sig["exit_long"] = exit_long.astype(bool)

    positions = np.zeros(len(df_sig), dtype=int)
    in_pos = 0

    for i in range(len(df_sig)):
        if in_pos == 0:
            if entry_long.iloc[i]:
                in_pos = 1
        else:
            if exit_long.iloc[i]:
                in_pos = 0
        positions[i] = in_pos

    df_sig["position"] = positions
    return df_sig

import pandas as pd

def detect_regimes(df: pd.DataFrame, window: int = 252, min_periods: int = 24, low_q: float = 1.0 / 3.0, high_q: float = 2.0 / 3.0) -> pd.DataFrame:
    df_regime = df.copy()
    if df_regime.empty or "vol_24" not in df_regime.columns:
        df_regime["regime"] = "mid_vol"
        return df_regime

    vol = df_regime["vol_24"]
    q_low = vol.rolling(window=window, min_periods=min_periods).quantile(low_q)
    q_high = vol.rolling(window=window, min_periods=min_periods).quantile(high_q)

    regime = pd.Series("mid_vol", index=df_regime.index, dtype="object")
    valid = q_low.notna() & q_high.notna() & vol.notna()
    regime.loc[valid & (vol <= q_low)] = "low_vol"
    regime.loc[valid & (vol >= q_high)] = "high_vol"
    df_regime["regime"] = regime
    return df_regime

import pandas as pd

def resample_ohlcv(df_1m: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    if df_1m.empty:
        return df_1m.copy()

    # Map timeframe strings to pandas freq strings
    freq_map = {
        "5m": "5min",
        "15m": "15min",
        "30m": "30min",
        "1h": "1h",
        "4h": "4h",
        "1d": "1D",
        "1w": "1W",
        "1M": "1MS",
    }
    freq = freq_map.get(target_tf, target_tf)

    resampled = df_1m.resample(freq).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    resampled = resampled.dropna()
    resampled.index.name = "timestamp"
    return resampled

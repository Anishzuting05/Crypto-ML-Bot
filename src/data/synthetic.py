from pathlib import Path
import numpy as np
import pandas as pd
from src.logger import logger

def generate_synthetic_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    start: str = "2022-01-01",
    end: str = "2024-01-01",
    seed: int = 42
) -> pd.DataFrame:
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
    freq = freq_map.get(timeframe, "1h")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start, end=end, freq=freq, tz="UTC")
    n = len(timestamps)

    trend = np.cumsum(rng.normal(0, 0.0005, size=n))
    ou = np.zeros(n)
    theta = 0.05
    for t in range(1, n):
        ou[t] = ou[t - 1] - theta * ou[t - 1] + rng.normal(0, 0.008)

    log_price = np.log(30000.0) + trend + ou
    close_prices = np.exp(log_price)

    open_prices = np.empty(n)
    open_prices[0] = close_prices[0]
    open_prices[1:] = close_prices[:-1]

    high_noise = 1.0 + rng.uniform(0.0, 0.002, size=n)
    low_noise = 1.0 - rng.uniform(0.0, 0.002, size=n)

    high_prices = np.maximum(open_prices, close_prices) * high_noise
    low_prices = np.minimum(open_prices, close_prices) * low_noise
    volumes = rng.lognormal(mean=np.log(1000.0), sigma=0.5, size=n)

    df = pd.DataFrame(
        {
            "open": open_prices,
            "high": high_prices,
            "low": low_prices,
            "close": close_prices,
            "volume": volumes,
        },
        index=timestamps,
    )
    df.index.name = "timestamp"
    return df

if __name__ == "__main__":
    df = generate_synthetic_ohlcv()
    output_dir = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "synthetic_BTCUSDT_1h.parquet"
    df.to_parquet(out_path)
    logger.info(f"Saved synthetic OHLCV data to {out_path} ({len(df)} rows)")

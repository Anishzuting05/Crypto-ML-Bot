import asyncio
import pandas as pd
from src.data.partitions import get_partition_path
from src.data.multi_fetcher import fetch_universe_async, fetch_pair_timeframe

def test_partition_path_construction():
    p = get_partition_path("BTC/USDT", "1h", 2023, "raw")
    assert "exchange=binance" in str(p)
    assert "symbol=BTCUSDT" in str(p)
    assert "timeframe=1h" in str(p)
    assert "year=2023" in str(p)
    assert p.name == "part.parquet"

def test_per_pair_synthetic_seed_difference():
    # Verify synthetic fallback produces distinct data for different pairs
    res_btc = asyncio.run(
        fetch_pair_timeframe(
            exchange=None,
            semaphore=asyncio.Semaphore(5),
            symbol="BTC/USDT",
            timeframe="1h",
            start_str="2023-01-01",
            end_str="2023-02-01",
            use_network=False,
        )
    )
    res_eth = asyncio.run(
        fetch_pair_timeframe(
            exchange=None,
            semaphore=asyncio.Semaphore(5),
            symbol="ETH/USDT",
            timeframe="1h",
            start_str="2023-01-01",
            end_str="2023-02-01",
            use_network=False,
        )
    )

    p_btc = get_partition_path("BTC/USDT", "1h", 2023, "raw")
    p_eth = get_partition_path("ETH/USDT", "1h", 2023, "raw")

    df_btc = pd.read_parquet(p_btc)
    df_eth = pd.read_parquet(p_eth)

    assert not df_btc.equals(df_eth)

def test_multi_fetcher_resumability():
    # First run fetches/generates
    summary1 = asyncio.run(
        fetch_universe_async(
            pairs=["BTC/USDT", "ETH/USDT"],
            timeframes=["1h", "4h"],
            start_str="2023-01-01",
            end_str="2023-02-01",
        )
    )
    assert not summary1.empty

    # Second run skips (resumable)
    summary2 = asyncio.run(
        fetch_universe_async(
            pairs=["BTC/USDT", "ETH/USDT"],
            timeframes=["1h", "4h"],
            start_str="2023-01-01",
            end_str="2023-02-01",
        )
    )
    assert (summary2["status"] == "cached").all()

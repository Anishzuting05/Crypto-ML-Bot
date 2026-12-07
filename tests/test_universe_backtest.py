import asyncio
from src.data.multi_fetcher import fetch_universe_async
from src.features.batch_engineer import run_batch_feature_engineering
from src.backtest.run_universe import run_universe_backtest

def test_universe_backtest_pipeline():
    pairs = ["BTC/USDT", "ETH/USDT"]
    timeframes = ["1h", "4h"]
    start_year = 2023
    end_year = 2024

    # Fetch raw synthetic partitions
    asyncio.run(
        fetch_universe_async(
            pairs=pairs,
            timeframes=timeframes,
            start_str="2023-01-01",
            end_str="2024-01-01",
        )
    )

    # Batch engineer features
    run_batch_feature_engineering(
        pairs=pairs,
        timeframes=timeframes,
        start_year=start_year,
        end_year=end_year,
    )

    # Run universe backtest
    results_df = run_universe_backtest(
        pairs=pairs,
        timeframes=timeframes,
        start_year=start_year,
        end_year=end_year,
    )

    # 2 strategies * 2 pairs * 2 timeframes * 2 variants = 16 rows
    assert len(results_df) == 16
    assert "status" in results_df.columns
    assert "strategy" in results_df.columns
    assert set(results_df["variant"].unique()) == {"baseline", "ml"}

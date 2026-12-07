import asyncio
import zlib
from pathlib import Path
import pandas as pd
import numpy as np
import ccxt.async_support as ccxt_async
import ccxt
from typing import List, Dict, Any, Optional

from src.config import get_settings, MAJOR_PAIRS, TIMEFRAMES_PHASE_1, DATA_START, DATA_END
from src.data.partitions import get_partition_path
from src.data.synthetic import generate_synthetic_ohlcv
from src.logger import logger

def timeframe_to_ms(tf: str) -> int:
    unit = tf[-1]
    val = int(tf[:-1])
    if unit == "m":
        return val * 60 * 1000
    elif unit == "h":
        return val * 3600 * 1000
    elif unit == "d":
        return val * 86400 * 1000
    elif unit == "w":
        return val * 7 * 86400 * 1000
    elif unit == "M":
        return val * 30 * 86400 * 1000
    return 3600 * 1000

async def fetch_pair_timeframe(
    exchange: Optional[ccxt_async.binance],
    semaphore: asyncio.Semaphore,
    symbol: str,
    timeframe: str,
    start_str: str = DATA_START,
    end_str: str = DATA_END,
    use_network: bool = False
) -> Dict[str, Any]:
    settings = get_settings()
    mode_str = "DEMO" if settings.use_demo else ("TESTNET" if settings.testnet else "MAINNET")
    start_y = int(start_str[:4])
    end_y = int(end_str[:4])
    years = list(range(start_y, end_y + 1))
    
    # Check resumability: if all year partitions exist, load and return summary
    all_exist = True
    for y in years:
        p = get_partition_path(symbol, timeframe, y, "raw")
        if not p.exists():
            all_exist = False
            break

    if all_exist:
        logger.info(f"Partitions for {symbol} ({timeframe}) already exist. Skipping fetch.")
        total_rows = 0
        min_y, max_y = None, None
        for y in years:
            p = get_partition_path(symbol, timeframe, y, "raw")
            df_part = pd.read_parquet(p)
            total_rows += len(df_part)
            if not df_part.empty:
                y_min = df_part.index[0].year
                y_max = df_part.index[-1].year
                if min_y is None or y_min < min_y:
                    min_y = y_min
                if max_y is None or y_max > max_y:
                    max_y = y_max
        actual_range = f"{min_y}-{max_y}" if min_y is not None else "none"
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "mode": mode_str,
            "rows": total_rows,
            "years_fetched": actual_range,
            "status": "cached",
        }

    df_full = None

    if use_network and exchange is not None:
        async with semaphore:
            mode = mode_str
            logger.info(f"[{mode}] Fetching {symbol} ({timeframe})")
            try:
                start_ts = int(pd.Timestamp(start_str, tz="UTC").timestamp() * 1000)
                end_ts = int(pd.Timestamp(end_str, tz="UTC").timestamp() * 1000)
                tf_ms = timeframe_to_ms(timeframe)

                since = start_ts
                all_candles = []

                while since < end_ts:
                    retries = 0
                    candles = None
                    while retries < 6:
                        try:
                            candles = await exchange.fetch_ohlcv(
                                symbol, timeframe=timeframe, since=since, limit=1000
                            )
                            break
                        except (ccxt.RateLimitExceeded, ccxt.DDoSProtection,
                                ccxt.RequestTimeout, ccxt.NetworkError) as e:
                            retries += 1
                            wait = min(60, 2 ** retries)
                            logger.warning(
                                f"Retry {retries}/6 for {symbol} {timeframe} after "
                                f"{type(e).__name__}, waiting {wait}s"
                            )
                            await asyncio.sleep(wait)
                        except ccxt.BadSymbol:
                            logger.warning(f"BadSymbol: {symbol} not available.")
                            return {"symbol": symbol, "timeframe": timeframe,
                                    "mode": mode_str, "rows": 0, "years_fetched": "none",
                                    "status": "bad_symbol"}
                        except ccxt.ExchangeError as e:
                            logger.warning(f"ExchangeError (non-retryable): {e}")
                            break

                    if candles is None or len(candles) == 0:
                        logger.error(
                            f"[{mode}] {symbol} {timeframe}: network fetch FAILED after "
                            f"retries. NOT falling back to synthetic. Recording failure."
                        )
                        return {"symbol": symbol, "timeframe": timeframe,
                                "mode": mode_str, "rows": 0, "years_fetched": "none",
                                "status": "fetch_failed"}

                    valid_candles = [c for c in candles if c[0] < end_ts]
                    all_candles.extend(valid_candles)
                    last_ts = candles[-1][0]
                    if last_ts <= since:
                        break
                    since = last_ts + tf_ms

                if all_candles:
                    df_full = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])
                    df_full["timestamp"] = pd.to_datetime(df_full["timestamp"], unit="ms", utc=True)
                    df_full.set_index("timestamp", inplace=True)
                    df_full = df_full[~df_full.index.duplicated(keep="first")].sort_index().dropna()
                    logger.info(f"[{mode}] {symbol} {timeframe}: {len(df_full)} rows, {df_full.index[0]} to {df_full.index[-1]}")

            except Exception as e:
                logger.error(f"Error fetching network data for {symbol} ({timeframe}): {e}")
                df_full = None

            if df_full is not None and not df_full.empty:
                expected_min_rows = {
                    "5m": 300000, "15m": 100000, "30m": 50000,
                    "1h": 20000, "4h": 5000, "1d": 1000, "1w": 200, "1M": 24,
                }
                min_expected = expected_min_rows.get(timeframe, 100)

                if len(df_full) < min_expected:
                    logger.error(
                        f"[{mode}] {symbol} {timeframe}: only {len(df_full)} rows "
                        f"(expected >={min_expected}). Likely wrong endpoint "
                        f"(testnet returns recent-only data). Discarding."
                    )
                    df_full = None

    if df_full is None or df_full.empty:
        if use_network:
            logger.error(
                f"[{mode_str}] {symbol} {timeframe}: no data from network. "
                f"Returning failure (no synthetic fallback in network mode)."
            )
            return {"symbol": symbol, "timeframe": timeframe,
                    "mode": mode_str, "rows": 0,
                    "years_fetched": "none", "status": "fetch_failed"}
        # Only reachable when use_network=False
        seed = 42 + (zlib.crc32(symbol.encode()) % 10000)
        logger.info(f"[SYNTHETIC] Generating {symbol} ({timeframe}) seed {seed}")
        df_full = generate_synthetic_ohlcv(
            symbol=symbol, timeframe=timeframe,
            start=start_str, end=end_str, seed=seed,
        )

    # Save to yearly partitions
    for y in years:
        df_year = df_full[df_full.index.year == y]
        if not df_year.empty:
            p_path = get_partition_path(symbol, timeframe, y, "raw")
            df_year.to_parquet(p_path)

    if df_full is not None and len(df_full) > 0:
        actual_range = f"{df_full.index[0].year}-{df_full.index[-1].year}"
    else:
        actual_range = "none"

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "mode": mode_str,
        "rows": len(df_full) if df_full is not None else 0,
        "years_fetched": actual_range,
        "status": "success",
    }

async def fetch_universe_async(
    pairs: List[str] = MAJOR_PAIRS,
    timeframes: List[str] = TIMEFRAMES_PHASE_1,
    start_str: str = DATA_START,
    end_str: str = DATA_END
) -> pd.DataFrame:
    settings = get_settings()
    use_network = True

    semaphore = asyncio.Semaphore(5)
    exchange = None

    if use_network:
        opts = {"enableRateLimit": True}
        if settings.api_key and settings.api_secret:
            opts["apiKey"] = settings.api_key
            opts["secret"] = settings.api_secret
        exchange = ccxt_async.binance(opts)
        if settings.use_demo:
            try:
                exchange.enableDemoTrading(True)
            except AttributeError:
                logger.warning("ccxt version does not support enableDemoTrading, falling back to set_sandbox_mode")
                exchange.set_sandbox_mode(True)
        elif settings.testnet:
            exchange.set_sandbox_mode(True)

    tasks = []
    for symbol in pairs:
        for tf in timeframes:
            tasks.append(fetch_pair_timeframe(exchange, semaphore, symbol, tf, start_str, end_str, use_network))

    results = await asyncio.gather(*tasks)

    if exchange is not None:
        await exchange.close()

    summary_df = pd.DataFrame(results)
    return summary_df

def run_multi_fetcher() -> pd.DataFrame:
    summary_df = asyncio.run(fetch_universe_async())
    print("\n===================================================================")
    print("                MULTI-ASSET FETCHER SUMMARY TABLE                  ")
    print("===================================================================")
    print(summary_df.to_string(index=False))
    print("===================================================================\n")
    return summary_df

if __name__ == "__main__":
    run_multi_fetcher()

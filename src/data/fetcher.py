from pathlib import Path
import pandas as pd
from src.config import get_settings
from src.data.exchange import ExchangeClient, ExchangeError
from src.data.synthetic import generate_synthetic_ohlcv
from src.logger import logger

def get_historical_data(
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    start: str = "2022-01-01",
    end: str = "2024-01-01"
) -> pd.DataFrame:
    settings = get_settings()
    symbol_safe = symbol.replace("/", "").replace("-", "")
    data_dir = Path(__file__).resolve().parent.parent.parent / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / f"{symbol_safe}_{timeframe}.parquet"

    df = None
    try:
        client = ExchangeClient(settings)
        logger.info(f"[NETWORK] Fetching {symbol} {timeframe} from Binance...")
        df = client.fetch_ohlcv(symbol=symbol, timeframe=timeframe)
    except Exception as e:
        logger.warning(f"[NETWORK] Failed ({e}). Falling back to synthetic.")
        df = None

    if df is None:
        logger.warning(f"API keys missing or exchange unavailable. Generating synthetic OHLCV data for {symbol}.")
        df = generate_synthetic_ohlcv(symbol=symbol, timeframe=timeframe, start=start, end=end)

    df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()
    df = df.dropna()

    df.to_parquet(cache_path)
    logger.info(f"Cached historical data to {cache_path} ({len(df)} rows)")
    return df

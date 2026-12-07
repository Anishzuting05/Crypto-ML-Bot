import ccxt
import pandas as pd
from typing import Optional, Dict, Any
from src.config import get_settings, Settings
from src.logger import logger

class ExchangeError(Exception):
    """Custom exception for exchange operation failures."""
    pass

class ExchangeClient:
    def __init__(self, settings: Optional[Settings] = None):
        if settings is None:
            settings = get_settings()
        self.settings = settings

        self.read_only = not (bool(self.settings.api_key) and bool(self.settings.api_secret))

        options = {
            "enableRateLimit": True,
        }
        if not self.read_only:
            options["apiKey"] = self.settings.api_key
            options["secret"] = self.settings.api_secret

        try:
            self.exchange = ccxt.binance(options)
            if self.settings.use_demo:
                try:
                    self.exchange.enableDemoTrading(True)
                except AttributeError:
                    logger.warning("ccxt version does not support enableDemoTrading, falling back to set_sandbox_mode")
                    self.exchange.set_sandbox_mode(True)
            elif self.settings.testnet:
                self.exchange.set_sandbox_mode(True)
        except Exception as e:
            logger.warning(f"Could not initialize ccxt.binance exchange client: {e}")
            self.exchange = None

    def fetch_ohlcv(
        self,
        symbol: str = "BTC/USDT",
        timeframe: str = "1h",
        since: Optional[int] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        if self.exchange is None:
            raise ExchangeError("Exchange client is not initialized.")
        try:
            raw = self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
            df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df.set_index("timestamp", inplace=True)
            return df
        except Exception as e:
            raise ExchangeError(f"Failed to fetch OHLCV: {e}") from e

    def fetch_balance(self) -> Dict[str, Any]:
        if self.exchange is None:
            raise ExchangeError("Exchange client is not initialized.")
        try:
            return self.exchange.fetch_balance()
        except Exception as e:
            raise ExchangeError(f"Failed to fetch balance: {e}") from e

    def create_market_order(self, symbol: str, side: str, amount: float) -> Dict[str, Any]:
        if self.read_only or not self.settings.api_key or not self.settings.api_secret:
            raise ExchangeError("Cannot create order: API keys are missing or client is in read-only mode.")
        if self.exchange is None:
            raise ExchangeError("Exchange client is not initialized.")
        try:
            return self.exchange.create_market_order(symbol, side, amount)
        except Exception as e:
            raise ExchangeError(f"Failed to create market order: {e}") from e

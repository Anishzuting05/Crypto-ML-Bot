import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

MAJOR_PAIRS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"]
TIMEFRAMES_PHASE_1 = ["5m", "15m", "30m", "1h", "4h", "1d"]
STRATEGIES = ["mean_reversion", "trend_following"]
from datetime import datetime, timezone
DATA_START = "2018-01-01"
DATA_END = datetime.now(timezone.utc).strftime("%Y-%m-%d")

@dataclass
class Settings:
    api_key: str
    api_secret: str
    testnet: bool
    use_demo: bool
    paper_trading: bool
    symbol: str
    timeframe: str
    fee_rate: float = 0.001
    slippage: float = 0.0005

def get_settings() -> Settings:
    api_key = os.getenv("BINANCE_API_KEY", "")
    api_secret = os.getenv("BINANCE_API_SECRET", "")
    testnet = os.getenv("TESTNET", "true").lower() in ("true", "1", "yes")
    use_demo = os.getenv("BINANCE_DEMO", "false").lower() == "true"
    paper_trading = os.getenv("PAPER_TRADING", "true").lower() in ("true", "1", "yes")
    symbol = os.getenv("SYMBOL", "BTC/USDT")
    timeframe = os.getenv("TIMEFRAME", "1h")

    if not testnet and not use_demo and not paper_trading:
        understand_real = os.getenv("I_UNDERSTAND_REAL_MONEY", "false").lower() == "true"
        if not understand_real:
            raise RuntimeError("Real-money trading disabled by default.")

    return Settings(
        api_key=api_key,
        api_secret=api_secret,
        testnet=testnet,
        use_demo=use_demo,
        paper_trading=paper_trading,
        symbol=symbol,
        timeframe=timeframe,
    )

import os
from pathlib import Path
import pandas as pd
from typing import Optional, Dict, Any
from src.config import get_settings
from src.data.exchange import ExchangeClient, ExchangeError
from src.risk.manager import RiskManager
from src.logger import logger

class Trader:
    def __init__(
        self,
        client: Optional[ExchangeClient] = None,
        risk_manager: Optional[RiskManager] = None,
        paper: bool = True,
        initial_equity: float = 10000.0,
    ):
        self.settings = get_settings()
        self.paper = paper
        self.risk_manager = risk_manager or RiskManager()
        self.client = client or ExchangeClient(self.settings)

        # Real-money double guard
        if not self.paper and not self.settings.testnet:
            understand_real = os.getenv("I_UNDERSTAND_REAL_MONEY", "false").lower() == "true"
            if not understand_real:
                raise RuntimeError("Real-money execution blocked. Enable testnet or set I_UNDERSTAND_REAL_MONEY=true.")

        self.equity = initial_equity
        self.peak_equity = initial_equity
        self.open_position: Optional[Dict[str, Any]] = None

        self.log_dir = Path(__file__).resolve().parent.parent.parent / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.paper_csv = self.log_dir / "paper_trades.csv"

        if not self.paper_csv.exists():
            df_init = pd.DataFrame(columns=["timestamp", "symbol", "side", "amount", "price", "equity", "status"])
            df_init.to_csv(self.paper_csv, index=False)

    def execute(self, symbol: str, side: str, price: float, amount: float, timestamp: Optional[Any] = None) -> Dict[str, Any]:
        if self.risk_manager.check_kill_switch(self.equity, self.peak_equity):
            logger.error("KILL SWITCH TRIGGERED! Drawdown limit exceeded. Execution blocked.")
            return {"status": "blocked", "reason": "kill_switch"}

        if timestamp is None:
            timestamp = pd.Timestamp.now(tz="UTC")

        if self.paper:
            logger.info(f"[PAPER] Order Executed: {side.upper()} {amount:.4f} {symbol} @ {price:.2f}")
            trade_record = {
                "timestamp": str(timestamp),
                "symbol": symbol,
                "side": side,
                "amount": amount,
                "price": price,
                "equity": self.equity,
                "status": "filled",
            }
            df_row = pd.DataFrame([trade_record])
            df_row.to_csv(self.paper_csv, mode="a", header=False, index=False)

            if side == "buy":
                self.open_position = {"symbol": symbol, "entry_price": price, "amount": amount}
            elif side == "sell":
                self.open_position = None

            return trade_record
        else:
            if self.client is None or self.client.read_only:
                raise ExchangeError("Live trading requested but client is in read-only mode or missing keys.")
            order = self.client.create_market_order(symbol, side, amount)
            logger.info(f"[LIVE] Market order placed: {order}")
            return order

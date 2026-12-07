from dataclasses import dataclass
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from src.backtest.metrics import calculate_metrics
from src.risk.manager import RiskManager

@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: Dict[str, Any]

class Backtester:
    def __init__(self, fee_rate: float = 0.001, slippage: float = 0.0005, timeframe_hours: float = 1.0, use_risk_manager: bool = True):
        self.fee_rate = fee_rate
        self.slippage = slippage
        self.timeframe_hours = timeframe_hours
        self.use_risk_manager = use_risk_manager
        self.risk_manager = RiskManager() if use_risk_manager else None

    def run(self, df: pd.DataFrame) -> BacktestResult:
        if df.empty:
            return BacktestResult(pd.Series(dtype=float), pd.DataFrame(), calculate_metrics(pd.Series(dtype=float), pd.DataFrame(), timeframe_hours=self.timeframe_hours, position_series=None))

        n = len(df)
        equity = np.ones(n, dtype=float)
        actual_pos = np.zeros(n, dtype=int)
        cash = 1.0
        peak_equity = 1.0
        units = 0.0
        in_pos = False
        entry_time, entry_price, entry_cost = None, 0.0, 0.0
        trades_list = []

        opens, closes, timestamps = df["open"].to_numpy(), df["close"].to_numpy(), df.index
        entry_signals = df["entry_long"].to_numpy(dtype=bool) if "entry_long" in df.columns else np.zeros(n, dtype=bool)
        exit_signals = df["exit_long"].to_numpy(dtype=bool) if "exit_long" in df.columns else np.zeros(n, dtype=bool)
        vols = df["predicted_vol"].to_numpy() if "predicted_vol" in df.columns else (df["vol_24"].to_numpy() if "vol_24" in df.columns else np.full(n, 0.01))

        for i in range(n):
            prev_equity = equity[i - 1] if i > 0 else 1.0
            peak_equity = max(peak_equity, prev_equity)
            
            kill_active = self.risk_manager is not None and self.risk_manager.check_kill_switch(prev_equity, peak_equity) if self.use_risk_manager else False
            stop_triggered = in_pos and i > 0 and self.risk_manager is not None and self.risk_manager.should_stop(entry_price, closes[i - 1], side="long") if self.use_risk_manager else False

            if in_pos and i > 0 and (exit_signals[i - 1] or stop_triggered or kill_active):
                exec_exit_price = opens[i] * (1.0 - self.fee_rate - self.slippage)
                proceeds = units * exec_exit_price
                cash += proceeds
                pnl = proceeds - entry_cost
                ret_pct = (exec_exit_price / entry_price) - 1.0
                trades_list.append({"entry_time": entry_time, "exit_time": timestamps[i], "entry_price": entry_price, "exit_price": exec_exit_price, "units": units, "pnl": pnl, "return_pct": ret_pct, "exit_reason": "kill_switch" if kill_active else ("stop_loss" if stop_triggered else "signal")})
                in_pos, units = False, 0.0
                equity[i] = cash

            elif not in_pos and i > 0 and entry_signals[i - 1] and not kill_active:
                exec_entry_price = opens[i] * (1.0 + self.fee_rate + self.slippage)
                if self.use_risk_manager and self.risk_manager is not None:
                    vol_i = float(vols[i - 1]) if np.isfinite(vols[i - 1]) else 0.01
                    target_units = self.risk_manager.size_position(prev_equity, exec_entry_price, vol_i)
                    units = min(target_units, cash / exec_entry_price)
                else:
                    units = cash / exec_entry_price

                if units > 0.0:
                    entry_cost = units * exec_entry_price
                    cash -= entry_cost
                    entry_price, entry_time = exec_entry_price, timestamps[i]
                    in_pos, actual_pos[i] = True, 1
                equity[i] = cash + units * closes[i]
            else:
                if in_pos: actual_pos[i] = 1
                equity[i] = cash + units * closes[i]

        if in_pos and n > 0:
            exec_exit_price = closes[-1] * (1.0 - self.fee_rate - self.slippage)
            proceeds = units * exec_exit_price
            cash += proceeds
            pnl = proceeds - entry_cost
            ret_pct = (exec_exit_price / entry_price) - 1.0
            trades_list.append({"entry_time": entry_time, "exit_time": timestamps[-1], "entry_price": entry_price, "exit_price": exec_exit_price, "units": units, "pnl": pnl, "return_pct": ret_pct, "exit_reason": "end_of_period"})
            equity[-1] = cash

        return BacktestResult(pd.Series(equity, index=timestamps, name="equity"), pd.DataFrame(trades_list), calculate_metrics(pd.Series(equity, index=timestamps, name="equity"), pd.DataFrame(trades_list), timeframe_hours=self.timeframe_hours, position_series=pd.Series(actual_pos, index=timestamps, name="position")))

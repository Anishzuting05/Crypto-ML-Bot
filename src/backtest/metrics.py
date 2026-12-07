from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

TIMEFRAME_HOURS = {
    "1m": 1 / 60,
    "5m": 5 / 60,
    "15m": 15 / 60,
    "30m": 30 / 60,
    "1h": 1.0,
    "4h": 4.0,
    "1d": 24.0,
    "1w": 168.0,
}

def timeframe_to_hours(tf: str) -> float:
    return TIMEFRAME_HOURS.get(tf, 1.0)

def calculate_metrics(
    equity_curve: pd.Series,
    trades: pd.DataFrame,
    timeframe_hours: float = 1.0,
    position_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    if equity_curve.empty:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "max_drawdown": 0.0,
            "max_dd_duration": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "payoff_ratio": 0.0,
            "num_trades": 0,
            "avg_trade_pnl": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "tail_ratio": 0.0,
            "time_in_market": 0.0,
        }

    initial_equity = equity_curve.iloc[0]
    final_equity = equity_curve.iloc[-1]
    total_return = (final_equity / initial_equity) - 1.0

    n_bars = len(equity_curve)
    total_years = (n_bars * timeframe_hours) / (365.25 * 24.0)

    if total_years > 0 and final_equity > 0:
        cagr = (final_equity / initial_equity) ** (1.0 / total_years) - 1.0
    else:
        cagr = 0.0

    returns = equity_curve.pct_change().dropna()
    periods_per_year = (365.25 * 24.0) / timeframe_hours if timeframe_hours > 0 else 365.25 * 24.0

    if len(returns) > 0 and returns.std() > 0:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(periods_per_year)
    else:
        sharpe = 0.0

    downside_squared = returns.clip(upper=0.0) ** 2
    downside_dev = np.sqrt(downside_squared.mean())
    if downside_dev > 0:
        sortino = (returns.mean() / downside_dev) * np.sqrt(periods_per_year)
    else:
        sortino = 0.0

    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    max_drawdown = float(drawdown.min())

    if max_drawdown != 0:
        calmar = cagr / abs(max_drawdown)
    else:
        calmar = 0.0

    is_underwater = (drawdown < 0).astype(int)
    if is_underwater.any():
        underwater_groups = (is_underwater != is_underwater.shift()).cumsum()
        underwater_lengths = is_underwater.groupby(underwater_groups).sum()
        max_dd_duration = int(underwater_lengths.max())
    else:
        max_dd_duration = 0

    if len(returns) > 0:
        q95 = returns.quantile(0.95)
        q05 = returns.quantile(0.05)
        if q05 != 0:
            tail_ratio = float(abs(q95 / q05))
        else:
            tail_ratio = 0.0
    else:
        tail_ratio = 0.0

    num_trades = len(trades)
    if num_trades > 0 and "pnl" in trades.columns and len(trades.dropna(subset=["pnl"])) > 0:
        valid_trades = trades.dropna(subset=["pnl"])
        wins = valid_trades[valid_trades["pnl"] > 0]
        losses = valid_trades[valid_trades["pnl"] < 0]

        win_rate = len(wins) / num_trades if num_trades > 0 else 0.0
        gross_profit = wins["pnl"].sum()
        gross_loss = abs(losses["pnl"].sum())
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
        avg_trade_pnl = float(valid_trades["pnl"].mean())

        avg_win = float(wins["pnl"].mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses["pnl"].mean()) if len(losses) > 0 else 0.0

        if avg_loss != 0:
            payoff_ratio = float(avg_win / abs(avg_loss))
        else:
            payoff_ratio = float("inf") if avg_win > 0 else 0.0
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_trade_pnl = 0.0
        avg_win = 0.0
        avg_loss = 0.0
        payoff_ratio = 0.0

    if position_series is not None and len(position_series) > 0:
        time_in_market = float(position_series.mean())
    else:
        time_in_market = 0.0

    if num_trades < 30:
        sharpe = float("nan")
        sortino = float("nan")
        calmar = float("nan")

    return {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "max_drawdown": float(max_drawdown),
        "max_dd_duration": int(max_dd_duration),
        "win_rate": float(win_rate),
        "profit_factor": float(profit_factor),
        "payoff_ratio": float(payoff_ratio),
        "num_trades": int(num_trades),
        "avg_trade_pnl": float(avg_trade_pnl),
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "tail_ratio": float(tail_ratio),
        "time_in_market": float(time_in_market),
    }

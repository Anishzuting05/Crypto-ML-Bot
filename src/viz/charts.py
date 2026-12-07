from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Optional, List
from src.ml.dataset import FEATURE_COLS
from src.logger import logger

def get_reports_dir() -> Path:
    reports_dir = Path(__file__).resolve().parent.parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir

def plot_equity(
    baseline_equity: pd.Series,
    ml_equity: Optional[pd.Series] = None,
    save_html: bool = True
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=baseline_equity.index, y=baseline_equity.values, mode="lines", name="Baseline Strategy"))
    if ml_equity is not None and not ml_equity.empty:
        fig.add_trace(go.Scatter(x=ml_equity.index, y=ml_equity.values, mode="lines", name="ML-Filtered Strategy"))

    fig.update_layout(
        title="Equity Curve Comparison",
        xaxis_title="Timestamp",
        yaxis_title="Equity (Normalized)",
        template="plotly_dark",
    )
    if save_html:
        fig.write_html(get_reports_dir() / "equity_comparison.html", include_plotlyjs="cdn")
        logger.info(f"Saved report to {get_reports_dir() / 'equity_comparison.html'}")
    return fig

def plot_drawdown(equity: pd.Series, save_html: bool = True) -> go.Figure:
    peak = equity.cummax()
    drawdown = (equity - peak) / peak

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown.values, fill="tozeroy", mode="lines", name="Drawdown", line=dict(color="red")))
    fig.update_layout(
        title="Strategy Drawdown",
        xaxis_title="Timestamp",
        yaxis_title="Drawdown (%)",
        template="plotly_dark",
    )
    if save_html:
        fig.write_html(get_reports_dir() / "drawdown.html", include_plotlyjs="cdn")
        logger.info(f"Saved report to {get_reports_dir() / 'drawdown.html'}")
    return fig

def plot_trades_on_price(
    df: pd.DataFrame,
    trades: pd.DataFrame,
    save_html: bool = True
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["close"], mode="lines", name="Close Price", line=dict(color="gray")))

    if not trades.empty:
        buy_trades = trades.dropna(subset=["entry_time", "entry_price"])
        sell_trades = trades.dropna(subset=["exit_time", "exit_price"])

        fig.add_trace(
            go.Scatter(
                x=buy_trades["entry_time"],
                y=buy_trades["entry_price"],
                mode="markers",
                name="Buy Entry",
                marker=dict(symbol="triangle-up", size=10, color="green"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sell_trades["exit_time"],
                y=sell_trades["exit_price"],
                mode="markers",
                name="Sell Exit",
                marker=dict(symbol="triangle-down", size=10, color="red"),
            )
        )

    fig.update_layout(
        title="Trades Overlay on Price",
        xaxis_title="Timestamp",
        yaxis_title="Price (USD)",
        template="plotly_dark",
    )
    if save_html:
        fig.write_html(get_reports_dir() / "trades_overlay.html", include_plotlyjs="cdn")
        logger.info(f"Saved report to {get_reports_dir() / 'trades_overlay.html'}")
    return fig

def plot_probability(df: pd.DataFrame, save_html: bool = True) -> go.Figure:
    fig = go.Figure()
    probs = df["prob"] if "prob" in df.columns else pd.Series(0.0, index=df.index)
    fig.add_trace(go.Scatter(x=df.index, y=probs.values, mode="lines", name="ML Probability"))
    fig.add_hline(y=0.55, line_dash="dash", line_color="orange", annotation_text="Threshold (0.55)")

    fig.update_layout(
        title="ML Meta-Model Entry Confidence Probability",
        xaxis_title="Timestamp",
        yaxis_title="Probability",
        template="plotly_dark",
    )
    if save_html:
        fig.write_html(get_reports_dir() / "ml_probability.html", include_plotlyjs="cdn")
        logger.info(f"Saved report to {get_reports_dir() / 'ml_probability.html'}")
    return fig

def plot_regimes(df: pd.DataFrame, save_html: bool = True) -> go.Figure:
    fig = go.Figure()
    regimes = df["regime"] if "regime" in df.columns else pd.Series("mid_vol", index=df.index)
    
    colors = {"low_vol": "blue", "mid_vol": "yellow", "high_vol": "red"}
    for reg_name in ["low_vol", "mid_vol", "high_vol"]:
        mask = (regimes == reg_name)
        if mask.any():
            fig.add_trace(
                go.Scatter(
                    x=df.index[mask],
                    y=df.loc[mask, "close"],
                    mode="markers",
                    name=reg_name,
                    marker=dict(size=4, color=colors.get(reg_name, "gray")),
                )
            )

    fig.update_layout(
        title="Market Regimes Visualization",
        xaxis_title="Timestamp",
        yaxis_title="Close Price",
        template="plotly_dark",
    )
    if save_html:
        fig.write_html(get_reports_dir() / "market_regimes.html", include_plotlyjs="cdn")
        logger.info(f"Saved report to {get_reports_dir() / 'market_regimes.html'}")
    return fig

def plot_feature_importance(pipe, feature_names: List[str] = FEATURE_COLS, save_html: bool = True) -> go.Figure:
    clf = pipe.named_steps["clf"] if hasattr(pipe, "named_steps") and "clf" in pipe.named_steps else pipe

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        importances = np.zeros(len(feature_names))

    fig = go.Figure()
    fig.add_trace(go.Bar(x=feature_names, y=importances, marker_color="teal"))
    fig.update_layout(
        title="Feature Importance / Absolute Coefficients",
        xaxis_title="Feature",
        yaxis_title="Importance Weight",
        template="plotly_dark",
    )
    if save_html:
        fig.write_html(get_reports_dir() / "feature_importance.html", include_plotlyjs="cdn")
        logger.info(f"Saved report to {get_reports_dir() / 'feature_importance.html'}")
    return fig

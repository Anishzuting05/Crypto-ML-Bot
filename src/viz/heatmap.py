from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Optional
from src.config import MAJOR_PAIRS, TIMEFRAMES_PHASE_1
from src.logger import logger

def get_reports_dir() -> Path:
    reports_dir = Path(__file__).resolve().parent.parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir

def prepare_pivot(results_df: pd.DataFrame, variant: str, strategy: str = "mean_reversion") -> pd.DataFrame:
    df_var = results_df[
        (results_df["variant"] == variant) &
        (results_df["strategy"] == strategy)
    ]
    if df_var.empty:
        pivot = pd.DataFrame(np.nan, index=MAJOR_PAIRS, columns=TIMEFRAMES_PHASE_1)
    else:
        pivot = df_var.pivot(index="symbol", columns="timeframe", values="sharpe")
        pivot = pivot.reindex(index=MAJOR_PAIRS, columns=TIMEFRAMES_PHASE_1)
    return pivot

def plot_sharpe_heatmap(
    results_df: pd.DataFrame,
    variant: str = "baseline",
    strategy: str = "mean_reversion",
    save_html: bool = True
) -> go.Figure:
    pivot = prepare_pivot(results_df, variant, strategy=strategy)
    order = ["5m", "15m", "30m", "1h", "4h", "1d"]
    pivot = pivot.reindex(columns=[c for c in order if c in pivot.columns])
    pivot = pivot.drop(columns=["1d"], errors="ignore")

    z_vals = pivot.values
    text_vals = np.where(np.isnan(z_vals), "NaN", np.round(z_vals, 2).astype(str))

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(pivot.columns),
            y=list(pivot.index),
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale="RdYlGn",
            zmid=0.0,
            colorbar=dict(title="Sharpe Ratio"),
        )
    )

    strat_title = strategy.replace("_", " ").title()
    title_text = f"Sharpe Ratio Heatmap — {variant.capitalize()} ({strat_title})"
    fig.update_layout(
        title=title_text,
        xaxis_title="Timeframe",
        yaxis_title="Trading Pair",
        template="plotly_dark",
        annotations=[
            dict(
                x=0.5,
                y=-0.18,
                xref="paper",
                yref="paper",
                text="* Gray = insufficient data or zero trades. Values show out-of-sample Sharpe ratio. Cells with no value = fewer than 30 trades.",
                showarrow=False,
                font=dict(size=12, color="gray"),
            )
        ],
    )

    if save_html:
        out_path = get_reports_dir() / f"sharpe_heatmap_{variant}_{strategy}.html"
        fig.write_html(out_path, include_plotlyjs="cdn")
        logger.info(f"Saved heatmap report to {out_path}")

    return fig

def plot_sharpe_delta_heatmap(
    results_df: pd.DataFrame,
    strategy: str = "mean_reversion",
    save_html: bool = True
) -> go.Figure:
    p_base = prepare_pivot(results_df, "baseline", strategy=strategy)
    p_ml = prepare_pivot(results_df, "ml", strategy=strategy)

    p_delta = p_ml - p_base
    order = ["5m", "15m", "30m", "1h", "4h", "1d"]
    p_delta = p_delta.reindex(columns=[c for c in order if c in p_delta.columns])
    p_delta = p_delta.drop(columns=["1d"], errors="ignore")
    z_vals = p_delta.values
    text_vals = np.where(np.isnan(z_vals), "NaN", np.round(z_vals, 2).astype(str))

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(p_delta.columns),
            y=list(p_delta.index),
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale="RdYlGn",
            zmid=0.0,
            colorbar=dict(title="Sharpe Delta"),
        )
    )

    strat_title = strategy.replace("_", " ").title()
    fig.update_layout(
        title=f"Sharpe Ratio Delta Heatmap — (ML-Filtered minus Baseline, {strat_title})",
        xaxis_title="Timeframe",
        yaxis_title="Trading Pair",
        template="plotly_dark",
        annotations=[
            dict(
                x=0.5,
                y=-0.18,
                xref="paper",
                yref="paper",
                text="* Gray = insufficient data or zero trades. Positive values indicate ML improvement over baseline. Cells with no value = fewer than 30 trades.",
                showarrow=False,
                font=dict(size=12, color="gray"),
            )
        ],
    )

    if save_html:
        out_path = get_reports_dir() / f"sharpe_heatmap_delta_{strategy}.html"
        fig.write_html(out_path, include_plotlyjs="cdn")
        logger.info(f"Saved heatmap report to {out_path}")

    return fig

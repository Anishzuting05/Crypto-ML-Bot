from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from src.logger import logger

def get_reports_dir() -> Path:
    reports_dir = Path(__file__).resolve().parent.parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir

def plot_metrics_table(
    results_df: pd.DataFrame,
    top_n: int = 15,
    save_html: bool = True
) -> go.Figure:
    """
    Generates interactive Plotly HTML metrics table reports for both 'ml' and 'baseline' variants.
    Shows top_n strategies sorted by Sharpe ratio per strategy.
    """
    reports_dir = get_reports_dir()
    figs = {}

    for variant in ["ml", "baseline"]:
        df_var = results_df[results_df["variant"] == variant].copy()
        if df_var.empty:
            logger.warning(f"No results found for variant: {variant}")
            continue

        top_rows = []
        strategies = df_var["strategy"].unique() if "strategy" in df_var.columns else ["mean_reversion"]
        for strat in sorted(strategies):
            strat_df = df_var[df_var["strategy"] == strat].copy()
            strat_df = strat_df.sort_values(by="sharpe", ascending=False, na_position="last").head(top_n)
            top_rows.append(strat_df)

        if top_rows:
            combined = pd.concat(top_rows, ignore_index=True)
        else:
            combined = pd.DataFrame()

        if combined.empty:
            logger.warning(f"Combined metrics DataFrame is empty for variant {variant}")
            continue

        strategies_col = [s.replace("_", " ").title() for s in combined["strategy"]]
        symbols_col = combined["symbol"].tolist()
        timeframes_col = combined["timeframe"].tolist()

        def fmt_float(val, precision=2):
            if pd.isna(val) or val is None:
                return "NaN"
            return f"{val:.{precision}f}"

        def fmt_pct(val):
            if pd.isna(val) or val is None:
                return "NaN"
            return f"{val * 100:.1f}%"

        def fmt_int(val):
            if pd.isna(val) or val is None:
                return "0"
            return f"{int(val)}"

        sharpe_col = [fmt_float(v) for v in combined["sharpe"]]
        sortino_col = [fmt_float(v) for v in combined["sortino"]]
        calmar_col = [fmt_float(v) for v in combined["calmar"]]
        max_dd_col = [fmt_pct(v) for v in combined["max_drawdown"]]
        win_rate_col = [fmt_pct(v) for v in combined["win_rate"]]
        payoff_col = [fmt_float(v) for v in combined["payoff_ratio"]]
        market_time_col = [fmt_pct(v) for v in combined["time_in_market"]]
        trades_col = [fmt_int(v) for v in combined["num_trades"]]

        fig = go.Figure(
            data=[
                go.Table(
                    header=dict(
                        values=[
                            "<b>Strategy</b>",
                            "<b>Symbol</b>",
                            "<b>Timeframe</b>",
                            "<b>Sharpe</b>",
                            "<b>Sortino</b>",
                            "<b>Calmar</b>",
                            "<b>Max Drawdown</b>",
                            "<b>Win Rate</b>",
                            "<b>Payoff Ratio</b>",
                            "<b>Time in Market</b>",
                            "<b>Num Trades</b>",
                        ],
                        fill_color="#1E1E2E",
                        font=dict(color="white", size=13),
                        align="left",
                    ),
                    cells=dict(
                        values=[
                            strategies_col,
                            symbols_col,
                            timeframes_col,
                            sharpe_col,
                            sortino_col,
                            calmar_col,
                            max_dd_col,
                            win_rate_col,
                            payoff_col,
                            market_time_col,
                            trades_col,
                        ],
                        fill_color="#2A2A3C",
                        font=dict(color="#E0E0E0", size=12),
                        align="left",
                    ),
                )
            ]
        )

        var_title = "ML-Filtered" if variant == "ml" else "Baseline"
        fig.update_layout(
            title=f"Top {top_n} Strategy Configurations by Sharpe Ratio — {var_title}",
            template="plotly_dark",
            annotations=[
                dict(
                    x=0.5,
                    y=-0.08,
                    xref="paper",
                    yref="paper",
                    text="* Sharpe annualized using timeframe-aware periods/year. Combos with fewer than 30 trades show NaN.",
                    showarrow=False,
                    font=dict(size=12, color="gray"),
                )
            ],
        )

        if save_html:
            out_path = reports_dir / f"metrics_table_{variant}.html"
            fig.write_html(out_path, include_plotlyjs="cdn")
            logger.info(f"Saved metrics table report to {out_path}")

        figs[variant] = fig

    return figs.get("ml") or figs.get("baseline")

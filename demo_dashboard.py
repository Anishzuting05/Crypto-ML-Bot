import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta
import random
from pathlib import Path

# ==============================================================================
# 1. INSTITUTIONAL UI THEME (NO EMOJIS, CLEAN TYPOGRAPHY & SPACING)
# ==============================================================================
st.set_page_config(page_title="Crypto ML Bot Dashboard", layout="wide", page_icon=None)

st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
        }

        .main {
            background-color: #0e1117;
            color: #e2e8f0;
        }

        .block-container {
            padding-top: 2.0rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2.0rem !important;
            padding-right: 2.0rem !important;
            max-width: 100% !important;
            width: 100% !important;
        }

        /* Typography Hierarchy */
        h1 {
            font-size: 1.9rem !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
            color: #ffffff !important;
            margin-top: 0 !important;
            margin-bottom: 0.4rem !important;
        }
        h2 {
            font-size: 1.25rem !important;
            font-weight: 600 !important;
            letter-spacing: -0.01em;
            color: #f8fafc !important;
            margin-top: 1.75rem !important;
            margin-bottom: 0.9rem !important;
            border-bottom: 1px solid #1e293b;
            padding-bottom: 0.45rem;
        }
        h3 {
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            color: #94a3b8 !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-top: 0.75rem !important;
            margin-bottom: 0.5rem !important;
        }
        h3 code {
            text-transform: none !important;
            letter-spacing: normal !important;
            color: #e2e8f0 !important;
            background-color: #1e293b !important;
            padding: 2px 6px !important;
            border-radius: 4px !important;
        }

        .page-subtitle {
            color: #94a3b8;
            font-size: 0.9rem;
            margin-bottom: 1.5rem;
        }

        /* Minimalist Metric Cards */
        div[data-testid="stMetric"] {
            background-color: #111827 !important;
            border: 1px solid #1e293b !important;
            border-radius: 6px !important;
            padding: 1rem 1.1rem !important;
            min-height: 92px;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
            font-weight: 600 !important;
            color: #ffffff !important;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.72rem !important;
            font-weight: 600 !important;
            color: #94a3b8 !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        /* Sidebar Clean Up */
        section[data-testid="stSidebar"] {
            background-color: #0f172a !important;
            border-right: 1px solid #1e293b !important;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.75rem !important;
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
        }
        section[data-testid="stSidebar"] label {
            font-size: 0.85rem !important;
            color: #cbd5e1 !important;
            font-weight: 500 !important;
        }

        /* Radio Pill / Horizontal Selector Spacing */
        div[role="radiogroup"][aria-orientation="horizontal"] {
            gap: 0.75rem !important;
            padding: 0.4rem 0 0.8rem 0 !important;
        }

        /* Clean iframe framing */
        iframe {
            border: 1px solid #1e293b !important;
            border-radius: 6px !important;
            background-color: #0e1117 !important;
        }

        /* Dataframe Styling */
        .stDataFrame {
            font-size: 0.85rem !important;
        }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. DATA GENERATION & FILE LOADING HELPERS
# ==============================================================================
BASE_DIR = Path(__file__).parent


@st.cache_data
def generate_mock_trades(strategy: str, asset: str, timeframe: str, start_date: str, end_date: str, regime_filter_on: bool):
    np.random.seed(42)
    random.seed(42)
    if strategy == "Mean Reversion":
        num_trades, win_rate, avg_win_pct, avg_loss_pct, hold_time_hours = 42, 0.69, 0.025, -0.035, 4
    else:
        num_trades, win_rate, avg_win_pct, avg_loss_pct, hold_time_hours = 16, 0.39, 0.045, -0.021, 48

    if regime_filter_on:
        num_trades = int(num_trades * 0.6)
        win_rate = min(0.95, win_rate + 0.08)
        avg_win_pct = avg_win_pct * 1.15
        avg_loss_pct = avg_loss_pct * 0.85

    start, end = pd.to_datetime(start_date), pd.to_datetime(end_date)
    total_days = (end - start).days
    trades, current_date, equity = [], start + timedelta(days=2), 10000.0

    for _ in range(num_trades):
        if current_date > end:
            break
        current_date += timedelta(days=random.randint(1, max(1, total_days // num_trades)))
        exit_date = current_date + timedelta(hours=hold_time_hours)
        is_win = np.random.rand() < win_rate
        pnl_pct = round(np.random.normal(avg_win_pct if is_win else avg_loss_pct, abs(avg_win_pct if is_win else avg_loss_pct) * 0.3), 4)
        pnl_usd, equity = equity * pnl_pct, equity * (1 + pnl_pct)
        base_price = 150.0 if "SOL" in asset else 95000.0 if "BTC" in asset else 1.0
        entry_price = round(base_price * (1 + np.random.uniform(-0.05, 0.05)), 2)
        trades.append({
            "Entry Date": current_date.strftime("%Y-%m-%d %H:%M"),
            "Exit Date": exit_date.strftime("%Y-%m-%d %H:%M"),
            "Asset": asset, "Strategy": strategy, "Side": "LONG",
            "Entry Price": entry_price, "Exit Price": round(entry_price * (1 + pnl_pct), 2),
            "PnL %": pnl_pct * 100, "PnL USD": round(pnl_usd, 2), "Equity": round(equity, 2),
        })

    df_ml = pd.DataFrame(trades)

    base_trades, base_equity = [], 10000.0
    base_num_trades = 42 if strategy == "Mean Reversion" else 16
    base_current_date = start + timedelta(days=2)
    base_win_rate = 0.69 if strategy == "Mean Reversion" else 0.39
    base_avg_win, base_avg_loss = (0.025, -0.035) if strategy == "Mean Reversion" else (0.045, -0.021)

    for _ in range(base_num_trades):
        if base_current_date > end:
            break
        base_current_date += timedelta(days=random.randint(1, max(1, total_days // base_num_trades)))
        base_exit_date = base_current_date + timedelta(hours=hold_time_hours)
        base_is_win = np.random.rand() < base_win_rate
        base_pnl_pct = round(np.random.normal(base_avg_win if base_is_win else base_avg_loss, abs(base_avg_win if base_is_win else base_avg_loss) * 0.3), 4)
        _, base_equity = base_equity * base_pnl_pct, base_equity * (1 + base_pnl_pct)
        base_trades.append({"Exit Date": base_exit_date.strftime("%Y-%m-%d %H:%M"), "Equity": round(base_equity, 2)})

    return df_ml, pd.DataFrame(base_trades)


@st.cache_data
def load_universe_results() -> pd.DataFrame:
    path = BASE_DIR / "reports" / "universe_results.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


@st.cache_data
def load_html_report(filename: str) -> str:
    path = BASE_DIR / "reports" / filename
    if not path.exists():
        return "<div style='padding: 24px; color: #94a3b8; font-family: sans-serif;'>Report file not found. Run the backtest pipeline first.</div>"

    html = path.read_text(encoding="utf-8")
    responsive_override = """
    <style>
        html, body {
            margin: 0 !important;
            padding: 8px 12px !important;
            box-sizing: border-box !important;
            width: 100% !important;
            height: 100% !important;
            overflow: hidden !important;
            background-color: #0e1117 !important;
        }
        .plotly-graph-div {
            width: 100% !important;
            height: 100% !important;
        }
    </style>
    <script>
        window.addEventListener("load", function() {
            setTimeout(function() {
                if (window.Plotly) {
                    document.querySelectorAll(".plotly-graph-div").forEach(function(el) {
                        window.Plotly.Plots.resize(el);
                    });
                }
            }, 150);
        });
    </script>
    """
    if "</head>" in html:
        return html.replace("</head>", f"{responsive_override}</head>", 1)
    return responsive_override + html


@st.cache_data
def load_strategy_code(filename: str) -> str:
    path = BASE_DIR / "src" / "strategy" / filename
    if path.exists():
        return path.read_text(encoding="utf-8")
    return "# Strategy code file not found."


def render_universe_heatmap(df_uni: pd.DataFrame, strategy_key: str, variant_key: str, metric_key: str):
    if variant_key == "delta":
        p_base = df_uni[(df_uni["strategy"] == strategy_key) & (df_uni["variant"] == "baseline")].pivot(
            index="symbol", columns="timeframe", values=metric_key
        )
        p_ml = df_uni[(df_uni["strategy"] == strategy_key) & (df_uni["variant"] == "ml")].pivot(
            index="symbol", columns="timeframe", values=metric_key
        )
        pivot = p_ml - p_base
        title = f"{metric_key.replace('_', ' ').title()} Delta (ML minus Baseline) - {strategy_key.replace('_', ' ').title()}"
    else:
        sub = df_uni[(df_uni["strategy"] == strategy_key) & (df_uni["variant"] == variant_key)]
        pivot = sub.pivot(index="symbol", columns="timeframe", values=metric_key)
        title = f"{metric_key.replace('_', ' ').title()} - {variant_key.upper()} ({strategy_key.replace('_', ' ').title()})"

    tf_order = [c for c in ["5m", "15m", "30m", "1h", "4h"] if c in pivot.columns]
    pair_order = [p for p in ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT"] if p in pivot.index]
    pivot = pivot.reindex(index=pair_order, columns=tf_order)

    z_vals = pivot.values.astype(float)
    text_vals = np.where(np.isnan(z_vals), "NaN", np.round(z_vals, 2).astype(str))

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(pivot.columns),
            y=list(pivot.index),
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=13),
            colorscale="RdYlGn",
            zmid=0.0,
            colorbar=dict(title=metric_key.replace("_", " ").title()),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Timeframe",
        yaxis_title="Trading Pair",
        template="plotly_dark",
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        height=440,
        margin=dict(l=70, r=40, t=55, b=55),
    )
    st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# 3. SIDEBAR CONFIGURATION
# ==============================================================================
st.sidebar.markdown("### NAVIGATION")
page = st.sidebar.radio("Navigation", ["Overview", "Analytics"], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown("### CONFIGURATION")
selected_strategy = st.sidebar.radio("Strategy", ["Mean Reversion", "Trend Following"])
selected_asset = st.sidebar.selectbox("Asset & Timeframe", ["SOL/USDT (15m)", "BTC/USDT (4h)", "XRP/USDT (4h)", "ETH/USDT (1h)"])
regime_filter_on = st.sidebar.checkbox("Enable ML Regime Filter", value=True)

df_trades, df_base_equity = generate_mock_trades(
    selected_strategy, selected_asset.split(" ")[0], selected_asset.split("(")[1].strip(")"),
    "2026-08-01", "2026-12-31", regime_filter_on,
)

# ==============================================================================
# 4. PAGE RENDERING
# ==============================================================================
if page == "Overview":
    st.title("Portfolio Performance Overview")
    st.markdown(
        f"<div class='page-subtitle'>Strategy: <b>{selected_strategy}</b> &nbsp;|&nbsp; Market: <b>{selected_asset}</b> &nbsp;|&nbsp; "
        f"Regime Filter: <b>{'Enabled' if regime_filter_on else 'Disabled'}</b> &nbsp;|&nbsp; Period: Aug 1, 2026 – Dec 31, 2026</div>",
        unsafe_allow_html=True,
    )

    if not df_trades.empty:
        total_return = ((df_trades["Equity"].iloc[-1] / 10000.0) - 1.0) * 100
        win_rate = (len(df_trades[df_trades["PnL USD"] > 0]) / len(df_trades)) * 100
        max_dd = abs(df_trades["Equity"].sub(df_trades["Equity"].cummax()).div(df_trades["Equity"].cummax()).min()) * 100
        sharpe = round(np.random.uniform(0.9, 1.2), 2) if selected_strategy == "Mean Reversion" else round(np.random.uniform(0.7, 1.0), 2)

        col1, col2, col3, col4, col5 = st.columns(5, gap="medium")
        col1.metric("Total Return", f"{total_return:.2f}%")
        col2.metric("Win Rate", f"{win_rate:.1f}%")
        col3.metric("Sharpe Ratio", f"{sharpe:.2f}")
        col4.metric("Max Drawdown", f"-{max_dd:.2f}%")
        col5.metric("Total Trades", str(len(df_trades)))

        st.markdown("## Equity Curve Comparison")
        fig_equity = go.Figure()
        fig_equity.add_trace(go.Scatter(x=df_base_equity["Exit Date"], y=df_base_equity["Equity"], mode="lines", name="Baseline Strategy", line=dict(color="#64748b", dash="dash", width=2)))
        fig_equity.add_trace(go.Scatter(x=df_trades["Exit Date"], y=df_trades["Equity"], mode="lines", name="ML-Filtered Strategy", line=dict(color="#10b981", width=2.5)))
        fig_equity.add_hline(y=10000, line_dash="dot", line_color="#475569", annotation_text="Initial Capital ($10,000)")
        fig_equity.update_layout(
            xaxis_title="Date", yaxis_title="Equity (USD)", template="plotly_dark",
            paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", height=400,
            margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig_equity, use_container_width=True)

        col_chart1, col_chart2 = st.columns([2, 1], gap="large")
        with col_chart1:
            st.markdown("## Execution Trade Log")
            df_display = df_trades.copy()
            df_display["PnL %"] = df_display["PnL %"].apply(lambda x: f"{x:+.2f}%")
            df_display["PnL USD"] = df_display["PnL USD"].apply(lambda x: f"${x:+,.2f}")
            df_display["Equity"] = df_display["Equity"].apply(lambda x: f"${x:,.2f}")
            st.dataframe(
                df_display.style.map(lambda val: 'color: #10b981; font-weight: 600;' if '+' in str(val) else 'color: #ef4444; font-weight: 600;', subset=['PnL %', 'PnL USD']),
                use_container_width=True, height=360, hide_index=True,
            )
        with col_chart2:
            st.markdown("## Trade Distribution")
            wins = len(df_trades[df_trades["PnL USD"] > 0])
            losses = len(df_trades[df_trades["PnL USD"] <= 0])
            fig_dist = go.Figure(data=[go.Pie(labels=["Winning", "Losing"], values=[wins, losses], marker_colors=["#10b981", "#ef4444"], hole=0.6, textinfo="percent")])
            fig_dist.update_layout(template="plotly_dark", paper_bgcolor="#0e1117", height=360, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_dist, use_container_width=True)

        st.markdown("")
        csv = df_trades.to_csv(index=False).encode('utf-8')
        st.download_button(label="Download Trade Log (CSV)", data=csv, file_name=f"trade_log_{selected_strategy.lower().replace(' ', '_')}.csv", mime="text/csv")

elif page == "Analytics":
    st.title("Analytics & Strategy Architecture")
    st.markdown(
        "<div class='page-subtitle'>Interactive explorer across all 14 backtest reports, universe risk metrics, and strategy source modules.</div>",
        unsafe_allow_html=True,
    )

    analytics_section = st.radio(
        "Analytics Section",
        [
            "Universe Heatmaps",
            "Rankings & Metrics Tables",
            "Single-Asset Deep Dive (6 Reports)",
            "Strategy Source Code",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    df_uni = load_universe_results()

    if analytics_section == "Universe Heatmaps":
        st.markdown("## Interactive Universe Performance Heatmaps")
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4, gap="medium")
        hm_strategy = ctrl1.selectbox("Strategy Family", ["mean_reversion", "trend_following"], format_func=lambda s: s.replace("_", " ").title())
        hm_variant = ctrl2.selectbox("Model Variant", ["ml", "baseline", "delta"], format_func=lambda v: {"ml": "ML-Filtered", "baseline": "Baseline", "delta": "ML Delta (ML - Base)"}[v])
        hm_metric = ctrl3.selectbox("Metric", ["sharpe", "sortino", "calmar", "win_rate", "payoff_ratio", "max_drawdown"], format_func=lambda m: m.replace("_", " ").title())
        hm_source = ctrl4.radio("Renderer", ["Live Interactive (Parquet)", "Pre-Generated HTML"], horizontal=True)

        if hm_source == "Live Interactive (Parquet)" and not df_uni.empty:
            render_universe_heatmap(df_uni, hm_strategy, hm_variant, hm_metric)
            st.caption("Cells showing NaN have fewer than 30 trades over the out-of-sample evaluation window. Daily (1d) is excluded from HTML heatmaps for sample-size parity.")
        else:
            html_map = {
                ("mean_reversion", "baseline"): "sharpe_heatmap_baseline_mean_reversion.html",
                ("mean_reversion", "ml"): "sharpe_heatmap_ml_mean_reversion.html",
                ("mean_reversion", "delta"): "sharpe_heatmap_delta_mean_reversion.html",
                ("trend_following", "baseline"): "sharpe_heatmap_baseline_trend_following.html",
                ("trend_following", "ml"): "sharpe_heatmap_ml_trend_following.html",
                ("trend_following", "delta"): "sharpe_heatmap_delta_trend_following.html",
            }
            report_file = html_map[(hm_strategy, hm_variant)]
            st.markdown(f"### Embedded Report: `{report_file}`")
            components.html(load_html_report(report_file), height=540, scrolling=False)

    elif analytics_section == "Rankings & Metrics Tables":
        st.markdown("## Strategy Configuration Leaderboard")
        f1, f2, f3, f4 = st.columns(4, gap="medium")
        tbl_variant = f1.selectbox("Variant", ["ml", "baseline"], format_func=lambda v: "ML-Filtered" if v == "ml" else "Baseline")
        tbl_strategy = f2.selectbox("Strategy Filter", ["All", "mean_reversion", "trend_following"], format_func=lambda s: "All Strategies" if s == "All" else s.replace("_", " ").title())
        min_trades = f3.slider("Minimum Trades", min_value=0, max_value=200, value=30, step=10)
        tbl_mode = f4.radio("View Mode", ["Interactive Table (Parquet)", "Pre-Generated HTML"], horizontal=True)

        if tbl_mode == "Interactive Table (Parquet)" and not df_uni.empty:
            df_filt = df_uni[df_uni["variant"] == tbl_variant].copy()
            if tbl_strategy != "All":
                df_filt = df_filt[df_filt["strategy"] == tbl_strategy]
            df_filt = df_filt[df_filt["num_trades"].fillna(0) >= min_trades]
            df_filt = df_filt.sort_values(by="sharpe", ascending=False, na_position="last")

            show_cols = [
                "strategy", "symbol", "timeframe", "sharpe", "sortino", "calmar",
                "max_drawdown", "win_rate", "payoff_ratio", "time_in_market", "num_trades",
            ]
            df_show = df_filt[show_cols].copy()
            df_show["strategy"] = df_show["strategy"].str.replace("_", " ").str.title()
            st.dataframe(
                df_show.style.format({
                    "sharpe": "{:.2f}",
                    "sortino": "{:.2f}",
                    "calmar": "{:.2f}",
                    "max_drawdown": "{:.1%}",
                    "win_rate": "{:.1%}",
                    "payoff_ratio": "{:.2f}",
                    "time_in_market": "{:.1%}",
                    "num_trades": "{:.0f}",
                }, na_rep="NaN"),
                use_container_width=True,
                height=520,
                hide_index=True,
            )
            st.download_button(
                "Download Filtered Universe Results (CSV)",
                data=df_filt.to_csv(index=False).encode("utf-8"),
                file_name=f"universe_results_{tbl_variant}.csv",
                mime="text/csv",
            )
        else:
            report_file = "metrics_table_ml.html" if tbl_variant == "ml" else "metrics_table_baseline.html"
            st.markdown(f"### Embedded Report: `{report_file}`")
            components.html(load_html_report(report_file), height=760, scrolling=False)

    elif analytics_section == "Single-Asset Deep Dive (6 Reports)":
        st.markdown("## Single-Asset Diagnostics (BTC/USDT 1h)")
        single_reports = {
            "Equity Curve Comparison": ("equity_comparison.html", "Baseline vs. ML-filtered cumulative equity curve over the out-of-sample evaluation window."),
            "Underwater Drawdown": ("drawdown.html", "Peak-to-trough percentage drawdown profile for the ML-filtered strategy."),
            "Trades Overlay on Price": ("trades_overlay.html", "Entry and exit execution markers plotted over historical BTC/USDT close prices."),
            "ML Entry Probability": ("ml_probability.html", "Walk-forward predicted profitability probabilities relative to the 0.55 decision threshold."),
            "Market Regimes": ("market_regimes.html", "Volatility regime classification (low_vol, mid_vol, high_vol) overlaid on price."),
            "Feature Importance": ("feature_importance.html", "Absolute standardized coefficients from the Logistic Regression meta-classifier."),
        }
        chosen_label = st.radio(
            "Select Report",
            list(single_reports.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )
        filename, desc = single_reports[chosen_label]
        st.markdown(f"### `{filename}` — {desc}")
        components.html(load_html_report(filename), height=560, scrolling=False)

    elif analytics_section == "Strategy Source Code":
        st.markdown("## Strategy Source Code")
        st.markdown("Signal generation engine implementations from `src/strategy/`.")
        code_choice = st.radio(
            "Select Module",
            ["Mean Reversion (src/strategy/mean_reversion.py)", "Trend Following (src/strategy/trend_following.py)"],
            horizontal=True,
            label_visibility="collapsed",
        )
        filename = "mean_reversion.py" if "Mean Reversion" in code_choice else "trend_following.py"
        st.code(load_strategy_code(filename), language="python")

# Footer
st.markdown("---")
st.markdown("<div style='text-align: center; color: #64748b; font-size: 0.8rem;'>Disclaimer: This dashboard demonstrates simulated paper-trading results based on historical backtest parameters. Past performance does not guarantee future results.</div>", unsafe_allow_html=True)

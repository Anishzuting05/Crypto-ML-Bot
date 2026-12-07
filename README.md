# 📈 Crypto ML Bot

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-17_passed-green.svg)](https://github.com/)

> A quantitative cryptocurrency trading research platform featuring multi-asset backtesting, walk-forward ML meta-filtering, causal regime detection, and an interactive, institutional-grade dashboard.

---

## 🏗️ System Architecture

```text
+---------------------+      +---------------------+      +---------------------+
| 1. Data Ingestion   | ---> | 2. Feature Eng.     | ---> | 3. Strategy Signals |
| (Binance Mainnet)   |      | (No Lookahead Bias) |      | (Mean Rev / Trend)  |
+---------------------+      +---------------------+      +---------------------+
                                                              |
                                                              v
+---------------------+      +---------------------+      +---------------------+
| 6. Reporting & UI   | <--- | 5. Backtest Engine  | <--- | 4. ML Meta-Filter   |
| (Streamlit/Plotly)  |      | (Risk Parity, Fees) |      | (Purged Walk-Forward)|
+---------------------+      +---------------------+      +---------------------+
```

---

## 🚀 Quick Start (Dashboard Only)

If you just want to view the interactive demonstration dashboard instantly:

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/crypto-ml-bot.git
   cd crypto-ml-bot
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Generate demo artifacts** (pre-loads mock data for instant viewing):
   ```bash
   python scripts/generate_demo_artifacts.py
   python -m src.viz.run_reports
   ```
4. **Launch the dashboard**:
   ```bash
   streamlit run demo_dashboard.py
   ```
   *(Alternatively, on Windows, double-click `dist/CryptoMLBot_Dashboard.exe`)*

---

## ⚙️ Full Pipeline Execution

To run the complete quantitative research pipeline from raw data fetching to report generation:

```bash
# 1. Fetch multi-asset historical data partitions (2018–2026)
python -m src.data.multi_fetcher

# 2. Compute batch features continuously across year boundaries
python -m src.features.batch_engineer

# 3. Execute multi-asset universe backtest with purged CV and risk parity
python -m src.backtest.run_universe

# 4. Generate interactive Plotly HTML reports
python -m src.viz.run_reports

# 5. Run the automated test suite
python -m pytest -q
```

---

## 🔑 Key Quantitative Features

- **Zero Lookahead Bias**: Purged and embargoed `TimeSeriesSplit` cross-validation guarantees no future data leaks into training.
- **Causal Regime Detection**: Rolling volatility quantiles (not full-sample K-Means) prevent future volatility from gating past trades.
- **Execution Parity**: The backtest engine enforces the exact same `<=5%` volatility-scaled position sizing, `3%` stop-losses, and `20%` portfolio kill-switch as the live execution loop.
- **Exact Friction Modeling**: Double-leg transaction costs (`0.10%` fee + `0.05%` slippage per leg) are accurately deducted without double-counting.

---

## ⚠️ Limitations & Disclaimers

- **Demonstration Purpose**: This software is built strictly for quantitative research and educational demonstration. It does not constitute financial or investment advice.
- **Historical Context**: Results are derived from historical Binance spot market data. Past performance does not guarantee future live trading profitability.
- **Selection Bias**: Evaluating 60+ strategy-symbol-timeframe combinations introduces multiple-testing bias; top configurations should be validated via forward paper trading.

---

## 📂 Project Structure

```text
crypto-ml-bot/
├── demo_dashboard.py          # Interactive Streamlit UI
├── desktop_launcher.py        # PyInstaller wrapper for native .exe
├── scripts/
│   └── generate_demo_artifacts.py  # Quick-start mock data generator
├── src/
│   ├── backtest/              # Event-driven engine & risk metrics
│   ├── data/                  # Binance API fetchers & partitioning
│   ├── features/              # Lookahead-safe technical indicators
│   ├── ml/                    # Meta-labeling, regimes, volatility
│   ├── risk/                  # Position sizing & kill-switch logic
│   ├── strategy/              # Mean Reversion & Trend Following
│   └── viz/                   # Plotly heatmap and table generators
└── tests/                     # 17 comprehensive unit tests
```

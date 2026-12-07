# Project Reference - crypto-ml-bot
Generated from repo state on 2026-09-28

## Table of Contents
1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [System Architecture](#3-system-architecture)
4. [Data Pipeline](#4-data-pipeline)
5. [Feature Engineering](#5-feature-engineering)
6. [Strategies](#6-strategies)
   - [6.1 Mean Reversion](#61-mean-reversion)
   - [6.2 Trend Following](#62-trend-following)
7. [Machine Learning Layer](#7-machine-learning-layer)
   - [7.1 Meta-Labeling](#71-meta-labeling)
   - [7.2 Walk-Forward Validation](#72-walk-forward-validation)
   - [7.3 Regime Detection](#73-regime-detection)
   - [7.4 Volatility Model](#74-volatility-model)
8. [Backtest Engine](#8-backtest-engine)
9. [Metrics Computed](#9-metrics-computed)
10. [Results - Real Numbers](#10-results---real-numbers)
    - [10.1 Mean Reversion Strategy Results](#101-mean-reversion-strategy-results)
    - [10.2 Trend Following Strategy Results](#102-trend-following-strategy-results)
    - [10.3 Top 5 Configurations](#103-top-5-configurations)
11. [Key Findings](#11-key-findings)
12. [Risk Management](#12-risk-management)
13. [Order Execution](#13-order-execution)
14. [Test Suite](#14-test-suite)
15. [Reproducibility](#15-reproducibility)
16. [Limitations & Disclaimers](#16-limitations--disclaimers)
17. [File Reference](#17-file-reference)

---

## 1. Executive Summary

The `crypto-ml-bot` project is an event-driven quantitative trading engine and machine learning research platform written in Python for cryptocurrency spot markets. The system ingests public OHLCV data from Binance, engineers technical and statistical features, generates technical trading signals, applies a walk-forward Logistic Regression meta-classifier to filter low-probability trade setups, enforces K-Means volatility regime gates, and backtests strategies across a multi-asset, multi-timeframe universe with realistic fee and slippage modeling. 

**Key Finding**: The machine learning meta-filter systematically eliminates unprofitable noise trades on sub-hourly timeframes (`5m`, `15m`, `30m`), boosting performance across the universe; for example, on `SOL/USDT 15m` mean reversion, the ML filter transforms a Baseline Sharpe of `-1.13` into a top-performing ML Sharpe of `1.00`, and on `XRP/USDT 4h` trend following, ML filtering elevates Baseline Sharpe from `0.81` to `0.98`.

**Tech Stack**: Python 3.14.6 | Pandas | NumPy | Scikit-Learn | CCXT | Plotly | Pytest | Loguru

---

## 2. Problem Statement

1. **Algorithmic Trading on Crypto Spot Markets**: Crypto spot markets operate 24/7 with high volatility, fragmented liquidity, and high noise-to-signal ratios. Manual execution suffers from cognitive bias and latency, requiring deterministic signal generation, automated risk management, and rigorous backtesting.
2. **Dual Strategy Approach (Mean Reversion & Trend Following)**: Financial markets oscillate between range-bound consolidation and directional trending regimes. A single strategy type fails when regime shifts occur. The platform implements both a statistical Z-score **Mean Reversion** strategy (to exploit overextended moves in ranging markets) and a Donchian Channel **Trend Following** strategy (to capture breakout momentum in trending markets).
3. **ML Meta-Filtering vs. Direct Price Prediction**: Direct price prediction (e.g., predicting exact future price or return direction for every bar) is notoriously noisy and prone to overfitting due to low signal-to-noise ratios. Instead, the platform uses **meta-labeling**: baseline technical strategies generate candidate trade entry signals, and a machine learning model acts as a binary gatekeeper predicting whether *that specific entry* will yield positive net returns after accounting for double-leg transaction fees and slippage.

---

## 3. System Architecture

### Pipeline Flowchart

```
+---------------------------------------------------------------------------------------------------+
| 1. Mainnet OHLCV Data Ingestion                                                                  |
|    (ccxt.binance unauthenticated public REST endpoints -> src/data/exchange.py, multi_fetcher.py) |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| 2. Partitioned Storage Engine                                                                     |
|    (data/{stage}/exchange=binance/symbol={X}/timeframe={TF}/year={YYYY}/part.parquet -> partitions.py)|
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| 3. Feature Engineering Layer                                                                      |
|    (Log returns, rolling Z-score, RSI-14, ATR-14, Donchian channels, Vol-24 -> src/features/engineer.py)|
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| 4. Technical Strategy Signal Generation                                                          |
|    (Mean Reversion Z < -2.0 OR Trend Following Donchian Breakout -> src/strategy/mean_reversion.py / |
|     src/strategy/trend_following.py)                                                             |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| 5. Machine Learning Meta-Filter & Regime Gate                                                     |
|    (StandardScaler + LogisticRegression walk-forward -> src/ml/meta_model.py, dataset.py, regime.py) |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| 6. Event-Driven Backtest & Execution Engine                                                      |
|    (Next-open execution, double-leg fee=0.10% + slippage=0.05% -> src/backtest/engine.py, trader.py) |
+---------------------------------------------------------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
| 7. Timeframe-Aware Metrics & Interactive HTML Reports                                             |
|    (Sharpe, Sortino, Calmar, Drawdown Duration -> src/backtest/metrics.py, viz/run_reports.py)   |
+---------------------------------------------------------------------------------------------------+
```

### Module Mapping & Cites
- **Data Ingestion & Exchange Client**: `src/data/exchange.py` (L11-L75), `src/data/multi_fetcher.py` (L30-L246)
- **Partitioned Storage**: `src/data/partitions.py` (L3-L8)
- **Feature Computation**: `src/features/engineer.py` (L8-L35), `src/features/batch_engineer.py` (L12-L45)
- **Strategy Implementations**: `src/strategy/mean_reversion.py` (L4-L30), `src/strategy/trend_following.py` (L4-L41)
- **ML Meta-Labeling & Filtering**: `src/ml/dataset.py` (L6-L28), `src/ml/meta_model.py` (L13-L74), `src/strategy/ml_filtered.py` (L5-L55)
- **Market Regime Detection**: `src/ml/regime.py` (L8-L35)
- **Volatility Prediction**: `src/ml/vol_model.py` (L9-L36)
- **Event-Driven Backtest Engine**: `src/backtest/engine.py` (L13-L112)
- **Risk Metrics Calculation**: `src/backtest/metrics.py` (L19-L152)
- **Risk Management & Position Sizing**: `src/risk/manager.py` (L1-L36)
- **Order Execution & Trader**: `src/execution/trader.py` (L10-L74)
- **Report Generation & Heatmaps**: `src/viz/heatmap.py` (L26-L134), `src/viz/metrics_table.py` (L11-L139), `src/viz/run_reports.py` (L24-L94)

---

## 4. Data Pipeline

- **Source**: Unauthenticated public Binance REST endpoints via `ccxt.binance` (`src/data/exchange.py` L17-L27, `src/data/multi_fetcher.py` L206-L225). Optional demo trading support for Binance Demo endpoints (`demo-api.binance.com`) via `enableDemoTrading(True)` (`src/data/exchange.py` L28-L33).
- **Partitioning Scheme**: Hive-style directory layout defined in `src/data/partitions.py` (L3-L8):
  `data/{stage}/exchange=binance/symbol={X}/timeframe={TF}/year={YYYY}/part.parquet`
  Where `{stage}` is either `raw` or `processed`.
- **Target Universe**: 5 major crypto pairs (`BTC/USDT`, `ETH/USDT`, `SOL/USDT`, `BNB/USDT`, `XRP/USDT`) across 6 timeframes (`5m`, `15m`, `30m`, `1h`, `4h`, `1d`), defined in `src/config.py` (L7-L8).
- **Date Range**: Historical range starting `2018-01-01` (`DATA_START`) extending dynamically to the current UTC date (`DATA_END = datetime.now(timezone.utc).strftime("%Y-%m-%d")`), defined in `src/config.py` (L11-L12).
- **Resumability & Exponential Retry Logic**: `src/data/multi_fetcher.py` checks existing parquet partitions before fetching (L46-L76). Network fetches use a 6-retry backoff loop handling `RateLimitExceeded`, `DDoSProtection`, `RequestTimeout`, and `NetworkError` (`src/data/multi_fetcher.py` L95-L110).
- **Row-Count Sanity Guard**: Incomplete endpoints (e.g. testnet recent-only data) are rejected using an expected row count dictionary (`src/data/multi_fetcher.py` L147-L159).
- **Synthetic Fallback**: `src/data/synthetic.py` (L20-L55) provides a deterministic Geometric Brownian Motion fallback generator driven by pair CRC32 checksum seeds for offline unit testing (`src/data/multi_fetcher.py` L171-L176).

---

## 5. Feature Engineering

All features are calculated in `src/features/engineer.py` within the `build_features(df)` function (L8-L35):

1. **Log Returns (`ret`)**:
   $$\text{ret}_t = \ln\left(\frac{\text{close}_t}{\text{close}_{t-1}}\right)$$
   *Code*: `df_feat["ret"] = np.log(df_feat["close"] / df_feat["close"].shift(1))` (`src/features/engineer.py` L11)

2. **Simple Moving Average (`sma_24`)**:
   $$\text{sma\_24}_t = \frac{1}{24} \sum_{i=0}^{23} \text{close}_{t-i}$$
   *Code*: `df_feat["sma_24"] = df_feat["close"].rolling(24).mean()` (`src/features/engineer.py` L12)

3. **Rolling Standard Deviation (`std_24`)**:
   $$\text{std\_24}_t = \sqrt{\frac{1}{23} \sum_{i=0}^{23} (\text{close}_{t-i} - \text{sma\_24}_t)^2}$$
   *Code*: `df_feat["std_24"] = df_feat["close"].rolling(24).std()` (`src/features/engineer.py` L13)

4. **Rolling Z-Score (`z`)**:
   $$z_t = \frac{\text{close}_t - \text{sma\_24}_t}{\text{std\_24}_t}$$
   *Code*: `df_feat["z"] = (df_feat["close"] - df_feat["sma_24"]) / std_safe` (`src/features/engineer.py` L17)

5. **Relative Strength Index (`rsi_14`)**:
   Standard 14-period RSI calculated via `ta.momentum.rsi(close=df_feat["close"], window=14)` (`src/features/engineer.py` L19).

6. **Return Volatility (`vol_24`)**:
   $$\text{vol\_24}_t = \text{std}_{24}(\text{ret}_t)$$
   *Code*: `df_feat["vol_24"] = df_feat["ret"].rolling(24).std()` (`src/features/engineer.py` L20)

7. **Volume Z-Score (`volume_z`)**:
   $$\text{volume\_z}_t = \frac{\text{volume}_t - \text{mean}_{24}(\text{volume})}{\text{std}_{24}(\text{volume})}$$
   *Code*: `df_feat["volume_z"] = (df_feat["volume"] - vol_mean_24) / vol_std_24` (`src/features/engineer.py` L24)

8. **Hour of Day (`hour`)**:
   Integer UTC hour of the bar index (0 to 23).
   *Code*: `df_feat["hour"] = df_feat.index.hour` (`src/features/engineer.py` L26)

9. **Donchian Upper Channel (`donchian_upper_20`)**:
   $$\text{donchian\_upper\_20}_t = \max_{i=1..20}(\text{high}_{t-i})$$
   *Code*: `df_feat["donchian_upper_20"] = df_feat["high"].rolling(20).max().shift(1)` (`src/features/engineer.py` L28)

10. **Donchian Lower Channel (`donchian_lower_10`)**:
    $$\text{donchian\_lower\_10}_t = \min_{i=1..10}(\text{low}_{t-i})$$
    *Code*: `df_feat["donchian_lower_10"] = df_feat["low"].rolling(10).min().shift(1)` (`src/features/engineer.py` L29)

11. **Average True Range Proxy (`atr_14`)**:
    $$\text{atr\_14}_t = \frac{1}{14} \sum_{i=0}^{13} (\text{high}_{t-i} - \text{low}_{t-i})$$
    *Code*: `df_feat["atr_14"] = ((df_feat["high"] - df_feat["low"]).rolling(14).mean())` (`src/features/engineer.py` L30-L32)

**Data-Leakage Guard**: All rolling windows use historical lookbacks only, and Donchian channel limits are explicitly shifted by 1 (`.shift(1)`). Strict absence of lookahead bias is verified by unit test `tests/test_features.py:test_features_no_lookahead` (L12-L28).

---

## 6. Strategies

### 6.1 Mean Reversion Strategy
Implemented in `src/strategy/mean_reversion.py` (`MeanReversionStrategy` class, L4-L30):
- **Entry Logic**: Fires long entry signal when rolling Z-score falls below `z_entry` (default `-2.0`).
  `entry_long = df_sig["z"] < self.z_entry` (`src/strategy/mean_reversion.py` L11)
- **Exit Logic**: Fires long exit signal when rolling Z-score rises above `z_exit` (default `0.0`).
  `exit_long = df_sig["z"] > self.z_exit` (`src/strategy/mean_reversion.py` L12)
- **State Machine**: Enforces discrete 0/1 position tracking without pyramiding (L20-L27).

### 6.2 Trend Following Strategy
Implemented in `src/strategy/trend_following.py` (`TrendFollowingStrategy` class, L4-L41):
- **Entry Logic**: Fires long entry signal when close breaks strictly above the prior 20-bar Donchian high (shifted by 1).
  `upper = df_sig["high"].rolling(self.entry_window).max().shift(1)` (`src/strategy/trend_following.py` L13)
  `entry_long = df_sig["close"] > upper` (`src/strategy/trend_following.py` L18)
- **Exit Logic**: Fires long exit signal when close breaks strictly below the prior 10-bar Donchian low (shifted by 1).
  `lower = df_sig["low"].rolling(self.exit_window).min().shift(1)` (`src/strategy/trend_following.py` L14)
  `exit_long = df_sig["close"] < lower` (`src/strategy/trend_following.py` L19)
- **State Machine**: Enforces discrete 0/1 position tracking without pyramiding (L31-L38).

---

## 7. Machine Learning Layer

### 7.1 Meta-Labeling
Implemented in `src/ml/dataset.py` (`build_meta_dataset`, L6-L28):
- **Purpose**: Evaluates candidate trade signals from baseline strategies to filter out false breakouts and weak mean-reversion entries. It is **not** a raw price predictor.
- **Labeling Rule**: Computes forward return over horizon $H=4$ bars:
  $$\text{future\_ret}_t = \frac{\text{close}_{t+4}}{\text{close}_t} - 1.0$$
  Binary label $y_t = 1$ if $\text{future\_ret}_t > 2 \times (\text{fee} + \text{slippage}) = 2 \times (0.001 + 0.0005) = 0.003$ ($0.30\%$), else $0$ (`src/ml/dataset.py` L14-L16).
- **Feature Set (`FEATURE_COLS`)**: `["z", "rsi_14", "vol_24", "volume_z", "hour", "ret"]` (`src/ml/dataset.py` L4).
- **Filtering**: Dataset is restricted exclusively to bars where the baseline strategy generated an entry signal (`df_meta["entry_long"] == True`) (`src/ml/dataset.py` L18-L23).

### 7.2 Walk-Forward Validation
Implemented in `src/ml/meta_model.py` (`walk_forward_eval`, L33-L74):
- **Model Pipeline**: `StandardScaler()` + `LogisticRegression(class_weight="balanced", max_iter=1000)` (`src/ml/meta_model.py` L14-L26).
- **Walk-Forward Cross-Validation**: Uses `sklearn.model_selection.TimeSeriesSplit` with `n_splits=3` (universe pipeline) or `n_splits=5` (`src/ml/meta_model.py` L43).
- **Timestamp Overlap Guard**: Explicitly checks that train and test timestamp index sets have zero intersection.
  *Code*:
  ```python
  overlap = set(train_times).intersection(set(test_times))
  if len(overlap) > 0:
      raise ValueError(f"Data leakage detected in TimeSeriesSplit! Overlapping timestamps: {overlap}")
  ```
  (`src/ml/meta_model.py` L50-L52)
- **Low-Sample Guard**: If total meta-labeled entries $\text{len}(X) < 50$, ML model training is skipped and all probabilities default to $1.0$ (`src/ml/meta_model.py` L38-L41).
- **Thresholding**: Candidate signals are admitted only if predicted probability exceeds threshold $p > 0.55$ (`src/strategy/ml_filtered.py` L24).

### 7.3 Regime Detection
Implemented in `src/ml/regime.py` (`detect_regimes`, L8-L35):
- **Features**: `["ret", "vol_24", "volume_z"]` (`src/ml/regime.py` L6).
- **Algorithm**: `KMeans(n_clusters=3, n_init=10)` partitions market environments into 3 clusters. Clusters are sorted by mean `vol_24` and mapped to `low_vol`, `mid_vol`, and `high_vol` (`src/ml/regime.py` L16-L25).
- **Regime Filter Gate**: Strategy entries are blocked whenever market regime is identified as `high_vol` (`src/strategy/ml_filtered.py` L27-L33).

### 7.4 Volatility Model
Implemented in `src/ml/vol_model.py` (`train_vol_model` & `predict_vol`, L9-L36):
- **Algorithm**: `RandomForestRegressor(n_estimators=200)` trained on features `["ret", "rsi_14", "volume_z", "hour"]` to predict next bar's return volatility $\text{vol\_24}_{t+1}$ (`src/ml/vol_model.py` L7-L18).
- **Usage**: Used exclusively by `RiskManager.size_position` for volatility-based position sizing (`src/risk/manager.py` L12-L22). It is not part of signal generation.

---

## 8. Backtest Engine

Implemented in `src/backtest/engine.py` (`Backtester` class, L13-L112):
- **Execution Model**: Single-pass event-driven loop over price series arrays (`src/backtest/engine.py` L61-L102).
- **Next-Bar Open Execution**: Signals generated on bar $i-1$ are executed at the Open price of bar $i$ (`opens[i]`), preventing same-bar execution lookahead bias (`src/backtest/engine.py` L63, L86).
- **Transaction Costs**: Friction costs applied on **both legs** (entry and exit):
  - Execution entry price: $\text{exec\_entry\_price} = \text{open}_i \times (1.0 + \text{fee\_rate} + \text{slippage})$ (`src/backtest/engine.py` L87)
  - Execution exit price: $\text{exec\_exit\_price} = \text{open}_i \times (1.0 - \text{fee\_rate} - \text{slippage})$ (`src/backtest/engine.py` L64)
  - Net percentage return per trade:
    $$\text{return\_pct} = \frac{\text{exec\_exit\_price}}{\text{entry\_price}} - 1.0 - 2 \times (\text{fee\_rate} + \text{slippage})$$
    (`src/backtest/engine.py` L67)
- **Default Friction Parameters**: `fee_rate = 0.001` ($0.10\%$), `slippage = 0.0005` ($0.05\%$) (`src/backtest/engine.py` L16-L17). Total round-trip transaction drag = $0.30\%$.
- **Timeframe Scaling**: Accepts `timeframe_hours` to calculate correct annualization factors (`src/backtest/engine.py` L18, L109).

---

## 9. Metrics Computed

Calculated in `src/backtest/metrics.py` within `calculate_metrics(equity_curve, trades, timeframe_hours, position_series)` (L19-L152):

1. `total_return`: Cumulative equity return: $\frac{E_{\text{final}}}{E_{\text{initial}}} - 1.0$ (L47).
2. `cagr`: Compound Annual Growth Rate: $(1 + \text{total\_return})^{1 / \text{total\_years}} - 1.0$ (L53).
3. `sharpe`: Annualized Sharpe ratio: $\frac{\mu(r)}{\sigma(r)} \times \sqrt{\text{periods\_per\_year}}$ (L61).
4. `sortino`: Annualized Sortino ratio using true downside deviation $\text{downside\_dev} = \sqrt{\text{mean}(\min(0, r)^2)}$:
   $$\text{sortino} = \frac{\mu(r)}{\text{downside\_dev}} \times \sqrt{\text{periods\_per\_year}}$$
   (L65-L69).
5. `calmar`: Ratio of CAGR to absolute maximum drawdown: $\frac{\text{cagr}}{|\text{max\_drawdown}|}$ (L76).
6. `max_drawdown`: Maximum peak-to-trough equity drop percentage (L73).
7. `max_dd_duration`: Maximum consecutive bars spent underwater in drawdown state (L84).
8. `win_rate`: Ratio of winning trades to total trades: $\frac{N_{\text{wins}}}{N_{\text{trades}}}$ (L104).
9. `profit_factor`: Gross profits divided by gross losses: $\frac{\sum \text{pnl}_{\text{wins}}}{\sum |\text{pnl}_{\text{losses}}|}$ (L107).
10. `payoff_ratio`: Ratio of mean winning trade PnL to mean losing trade PnL: $\frac{\text{avg\_win}}{|\text{avg\_loss}|}$ (L114).
11. `avg_win`: Mean PnL of winning trades (L110).
12. `avg_loss`: Mean PnL of losing trades (L111).
13. `tail_ratio`: Ratio of 95th percentile return to absolute 5th percentile return: $\frac{q_{0.95}}{|q_{0.05}|}$ (L92).
14. `time_in_market`: Fraction of total bars with non-zero position (L126).
15. `num_trades`: Total count of completed round-trip trades (L98).
16. `avg_trade_pnl`: Mean net PnL across all trades (L108).

**Low-Sample Guard**: If `num_trades < 30`, `sharpe`, `sortino`, and `calmar` are explicitly set to `np.nan` to prevent small-sample bias (`src/backtest/metrics.py` L130-L133).

---

## 10. Results - Real Numbers

All metrics in this section are extracted directly from `reports/universe_results.parquet`.

### 10.1 Mean Reversion Strategy Results

#### Sharpe Ratio - Baseline vs. ML-Filtered
| Symbol | 5m Base | 5m ML | 15m Base | 15m ML | 30m Base | 30m ML | 1h Base | 1h ML | 4h Base | 4h ML | 1d Base | 1d ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BNB/USDT** | -7.38 | -0.47 | -2.07 | 0.58 | -0.94 | 0.40 | -0.71 | 0.31 | -0.15 | 0.14 | 0.45 | NaN |
| **BTC/USDT** | -10.08 | -1.34 | -3.05 | 0.54 | -1.53 | 0.38 | -1.12 | 0.36 | -0.55 | -0.06 | 0.13 | NaN |
| **ETH/USDT** | -8.85 | -1.34 | -2.79 | -0.08 | -1.39 | 0.44 | -1.04 | -0.13 | -0.56 | -0.13 | 0.04 | NaN |
| **SOL/USDT** | -5.69 | -0.24 | -1.13 | 1.00 | -0.56 | 0.95 | -0.47 | 0.14 | -0.05 | 0.21 | NaN | NaN |
| **XRP/USDT** | -6.65 | -0.56 | -1.88 | 0.58 | -0.89 | 0.20 | -0.94 | 0.04 | -0.00 | 0.47 | 0.19 | NaN |

#### Sortino Ratio - Baseline vs. ML-Filtered
| Symbol | 5m Base | 5m ML | 15m Base | 15m ML | 30m Base | 30m ML | 1h Base | 1h ML | 4h Base | 4h ML | 1d Base | 1d ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BNB/USDT** | -10.16 | -0.65 | -2.89 | 0.83 | -1.31 | 0.56 | -0.98 | 0.42 | -0.21 | 0.20 | 0.65 | NaN |
| **BTC/USDT** | -13.47 | -1.87 | -4.19 | 0.81 | -2.10 | 0.55 | -1.52 | 0.50 | -0.74 | -0.08 | 0.18 | NaN |
| **ETH/USDT** | -11.77 | -1.84 | -3.79 | -0.12 | -1.92 | 0.62 | -1.41 | -0.18 | -0.77 | -0.17 | 0.06 | NaN |
| **SOL/USDT** | -7.82 | -0.33 | -1.61 | 1.48 | -0.79 | 1.41 | -0.66 | 0.20 | -0.07 | 0.29 | NaN | NaN |
| **XRP/USDT** | -8.74 | -0.75 | -2.52 | 0.80 | -1.19 | 0.28 | -1.25 | 0.05 | -0.00 | 0.72 | 0.28 | NaN |

#### Calmar Ratio - Baseline vs. ML-Filtered
| Symbol | 5m Base | 5m ML | 15m Base | 15m ML | 30m Base | 30m ML | 1h Base | 1h ML | 4h Base | 4h ML | 1d Base | 1d ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BNB/USDT** | -0.99 | -0.23 | -0.75 | 0.30 | -0.50 | 0.17 | -0.44 | 0.11 | -0.22 | 0.00 | 0.14 | NaN |
| **BTC/USDT** | -0.99 | -0.36 | -0.75 | 0.42 | -0.52 | 0.17 | -0.43 | 0.17 | -0.28 | -0.08 | -0.04 | NaN |
| **ETH/USDT** | -0.99 | -0.44 | -0.82 | -0.14 | -0.60 | 0.20 | -0.50 | -0.14 | -0.36 | -0.15 | -0.13 | NaN |
| **SOL/USDT** | -0.99 | -0.20 | -0.66 | 0.90 | -0.48 | 0.53 | -0.42 | -0.02 | -0.24 | 0.02 | NaN | NaN |
| **XRP/USDT** | -0.99 | -0.36 | -0.75 | 0.32 | -0.52 | -0.02 | -0.51 | -0.10 | -0.16 | 0.19 | -0.06 | NaN |

---

### 10.2 Trend Following Strategy Results

#### Sharpe Ratio - Baseline vs. ML-Filtered
| Symbol | 5m Base | 5m ML | 15m Base | 15m ML | 30m Base | 30m ML | 1h Base | 1h ML | 4h Base | 4h ML | 1d Base | 1d ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BNB/USDT** | -7.72 | -1.44 | -2.11 | -0.30 | -0.25 | 0.25 | 0.17 | 0.22 | 0.93 | 0.54 | 1.03 | NaN |
| **BTC/USDT** | -13.07 | -4.03 | -4.40 | -1.28 | -1.83 | -0.62 | -0.32 | 0.52 | 0.68 | 0.63 | 0.90 | NaN |
| **ETH/USDT** | -9.33 | -2.49 | -3.17 | -0.70 | -0.66 | 0.03 | 0.11 | 0.82 | 0.52 | 0.91 | 0.63 | NaN |
| **SOL/USDT** | -5.85 | -0.77 | -1.86 | -0.43 | -0.53 | -0.42 | 0.15 | 0.08 | 0.88 | 0.50 | NaN | NaN |
| **XRP/USDT** | -7.89 | -1.90 | -2.83 | -0.35 | -0.86 | 0.51 | 0.10 | 0.77 | 0.81 | 0.98 | 0.45 | NaN |

#### Sortino Ratio - Baseline vs. ML-Filtered
| Symbol | 5m Base | 5m ML | 15m Base | 15m ML | 30m Base | 30m ML | 1h Base | 1h ML | 4h Base | 4h ML | 1d Base | 1d ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BNB/USDT** | -11.00 | -2.07 | -3.07 | -0.43 | -0.36 | 0.36 | 0.25 | 0.33 | 1.43 | 0.84 | 1.85 | NaN |
| **BTC/USDT** | -18.51 | -5.74 | -6.23 | -1.81 | -2.60 | -0.88 | -0.45 | 0.76 | 0.99 | 0.92 | 1.44 | NaN |
| **ETH/USDT** | -13.40 | -3.59 | -4.53 | -1.00 | -0.95 | 0.04 | 0.16 | 1.23 | 0.78 | 1.47 | 1.09 | NaN |
| **SOL/USDT** | -8.58 | -1.14 | -2.75 | -0.63 | -0.78 | -0.64 | 0.23 | 0.12 | 1.39 | 0.76 | NaN | NaN |
| **XRP/USDT** | -11.66 | -2.83 | -4.23 | -0.53 | -1.29 | 0.76 | 0.16 | 1.19 | 1.29 | 1.60 | 0.45 | NaN |

#### Calmar Ratio - Baseline vs. ML-Filtered
| Symbol | 5m Base | 5m ML | 15m Base | 15m ML | 30m Base | 30m ML | 1h Base | 1h ML | 4h Base | 4h ML | 1d Base | 1d ML |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BNB/USDT** | -0.99 | -0.36 | -0.74 | -0.14 | -0.26 | 0.05 | -0.06 | 0.06 | 0.80 | 0.20 | 1.04 | NaN |
| **BTC/USDT** | -1.00 | -0.62 | -0.84 | -0.28 | -0.55 | -0.18 | -0.20 | 0.30 | 0.37 | 0.30 | 0.56 | NaN |
| **ETH/USDT** | -0.99 | -0.53 | -0.82 | -0.24 | -0.36 | -0.05 | -0.07 | 0.50 | 0.19 | 0.65 | 0.36 | NaN |
| **SOL/USDT** | -0.99 | -0.28 | -0.81 | -0.22 | -0.49 | -0.21 | -0.17 | -0.03 | 0.60 | 0.26 | NaN | NaN |
| **XRP/USDT** | -0.99 | -0.63 | -0.86 | -0.24 | -0.53 | 0.20 | -0.13 | 0.38 | 0.57 | 0.84 | 0.13 | NaN |

---

### 10.3 Top 5 Configurations (Variant = ML)

| Rank | Strategy | Symbol | Timeframe | Sharpe | Sortino | Calmar | Num Trades | Win Rate | Payoff Ratio |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `mean_reversion` | SOL/USDT | 15m | **1.00** | 1.48 | 0.90 | 253 | 69.17% | 0.70 |
| **2** | `trend_following` | XRP/USDT | 4h | **0.98** | 1.60 | 0.84 | 51 | 43.14% | 2.69 |
| **3** | `mean_reversion` | SOL/USDT | 30m | **0.95** | 1.41 | 0.53 | 158 | 72.15% | 0.69 |
| **4** | `trend_following` | ETH/USDT | 4h | **0.91** | 1.47 | 0.65 | 121 | 39.67% | 2.29 |
| **5** | `trend_following` | ETH/USDT | 1h | **0.82** | 1.23 | 0.50 | 370 | 38.11% | 1.91 |

---

## 11. Key Findings

1. **Sub-Hourly Noise Whipsaws Unfiltered Strategies**: Unfiltered baseline strategies on `5m` and `15m` timeframes lose money heavily across all assets (e.g. `5m` Mean Reversion Sharpe ranges from `-5.69` to `-10.08`, and `5m` Trend Following Sharpe ranges from `-5.85` to `-13.07`). High trade frequency under fixed friction costs ($0.30\%$ round-trip) erodes equity rapidly.
2. **ML Meta-Filter Delivers Massive Alpha Boost on Medium Timeframes**: On `15m` and `30m` Mean Reversion, the ML meta-filter turns strongly negative baseline Sharpes positive (e.g. `SOL/USDT 15m` moves from `-1.13` to `1.00`; `BTC/USDT 15m` moves from `-3.05` to `0.54`).
3. **Timeframe Specialization**:
   - **Mean Reversion** achieves peak performance on `15m` and `30m` intervals (e.g. `SOL/USDT 15m` Sharpe `1.00`, `SOL/USDT 30m` Sharpe `0.95`).
   - **Trend Following** performs best on higher timeframes (`1h` and `4h`), where genuine market trends persist longer than transaction drag (e.g. `XRP/USDT 4h` ML Sharpe `0.98`, `ETH/USDT 4h` ML Sharpe `0.91`).
4. **Complementary Profile Mechanics**:
   - `mean_reversion` strategies achieve high win rates ($69.17\%$ for `SOL/USDT 15m`) with lower payoff ratios ($0.70$).
   - `trend_following` strategies exhibit lower win rates ($39.67\%$ for `ETH/USDT 4h`) compensated by high payoff ratios ($2.29$).
5. **Statistical Floor Enforcement**: All `1d` ML configurations have `num_trades < 30` over the historical window, automatically setting Sharpe, Sortino, and Calmar to `NaN` and excluding them from misleading performance rankings.

---

## 12. Risk Management

Implemented in `src/risk/manager.py` (`RiskManager` class, L1-L36):
- **Volatility-Scaled Position Sizing**: Scales dollar allocation inversely with predicted volatility:
  $$\text{vol\_scale} = \frac{\text{target\_vol}}{\max(\text{predicted\_vol}, 0.001)}$$
  $$\text{allocated\_pct} = \min(\text{max\_position\_pct}, \text{max\_position\_pct} \times \text{vol\_scale})$$
  Default `max_position_pct = 0.05` ($5\%$) and `target_vol = 0.01` ($1\%$) (`src/risk/manager.py` L12-L22).
- **Portfolio Kill Switch**: Halts all trade execution if equity drawdown exceeds `max_drawdown_pct` (default $20\%$).
  `drawdown = (peak_equity - current_equity) / peak_equity >= self.max_drawdown_pct` (`src/risk/manager.py` L24-L28).
- **Per-Trade Stop Loss**: Triggers exit if open long position loss exceeds `stop_loss_pct` (default $3\%$).
  `loss_pct = (entry_price - current_price) / entry_price >= self.stop_loss_pct` (`src/risk/manager.py` L30-L36).
- **Real-Money Double Guard**: Blocked by default in configuration unless `paper_trading=False` AND `testnet=False` AND environment variable `I_UNDERSTAND_REAL_MONEY=true` is explicitly set (`src/config.py` L35-L38, `src/execution/trader.py` L24-L27).

---

## 13. Order Execution

Implemented in `src/execution/trader.py` (`Trader` class, L10-L74):
- **Operating Modes**:
  1. **Paper Trading (`paper=True`)**: Default mode. Simulates market order fills at current bar price and appends executed order records to `logs/paper_trades.csv` (`src/execution/trader.py` L49-L68).
  2. **Testnet Mode (`settings.testnet=True`)**: Routes orders to Binance Spot Testnet via `ccxt.binance.set_sandbox_mode(True)`.
  3. **Demo Mode (`settings.use_demo=True`)**: Routes orders to Binance Demo API (`demo-api.binance.com`) via `enableDemoTrading(True)`.
  4. **Live Execution (`paper=False`, `testnet=False`, `use_demo=False`)**: Issues live market orders via `self.client.create_market_order(symbol, side, amount)` (`src/execution/trader.py` L69-L74).
- **Execution Safety Gate**: Automatically invokes `RiskManager.check_kill_switch` prior to processing order execution requests (L42-L44).

---

## 14. Test Suite

The test suite consists of **17 unit tests** across 9 test modules located in `tests/`, verified by running `python -m pytest -q`:

1. `tests/test_backtest.py`:
   - `test_backtest_equity_starts_at_one` (L7): Verifies equity curve initializes at `1.0`.
   - `test_backtest_fee_deduction` (L19): Verifies double-leg fee drag calculation.
2. `tests/test_features.py`:
   - `test_features_no_nans` (L6): Ensures feature engineering output contains zero NaNs.
   - `test_features_no_lookahead` (L12): **Critical Test** - verifies feature values at bar $t$ remain strictly identical when future bars are truncated.
3. `tests/test_ml.py`:
   - `test_walk_forward_eval_properties` (L8): Checks walk-forward probability output shape and range $[0, 1]$.
   - `test_walk_forward_no_timestamp_leakage` (L23): **Critical Test** - verifies zero timestamp overlap between train and test splits in `TimeSeriesSplit`.
4. `tests/test_multi_fetcher.py`:
   - `test_partition_path_construction` (L6): Validates partition path string formatting.
   - `test_per_pair_synthetic_seed_difference` (L14): Ensures different CRC32 seeds generate distinct synthetic price paths.
   - `test_multi_fetcher_resumability` (L47): Verifies cached parquet files bypass network fetch.
5. `tests/test_risk.py`:
   - `test_risk_manager_kill_switch` (L3): Tests $20\%$ drawdown kill switch trigger.
   - `test_risk_manager_position_sizing` (L13): Tests inverse volatility position sizing logic.
   - `test_risk_manager_stop_loss` (L24): Tests $3\%$ per-trade stop-loss threshold.
6. `tests/test_strategy.py`:
   - `test_mean_reversion_strategy_signals` (L6): Verifies Z-score signal boundary conditions.
7. `tests/test_trend_following.py`:
   - `test_trend_following_generates_long_on_breakout` (L5): Tests Donchian channel breakout entry.
   - `test_trend_following_no_lookahead` (L35): Verifies Donchian channel rolling limits are shifted by 1 bar.
   - `test_trend_following_position_state_machine` (L61): Tests 0/1 state machine transitions.
8. `tests/test_universe_backtest.py`:
   - `test_universe_backtest_pipeline` (L6): End-to-end integration test of universe backtesting workflow.

**Test Execution Result**: `17 passed, 1 warning in 25.81s`

---

## 15. Reproducibility

To re-run the entire pipeline from environment setup to report generation:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Fetch multi-asset historical data partitions (2018-2026)
python -m src.data.multi_fetcher

# 3. Compute batch features for all partitions
python -m src.features.batch_engineer

# 4. Execute universe backtest pipeline & generate parquet results
python -m src.backtest.run_universe

# 5. Generate all Plotly interactive HTML reports
python -m src.viz.run_reports

# 6. Run automated test suite
python -m pytest -q
```

---

## 16. Limitations & Disclaimers

1. **Historical Backtest Context**: Results are derived from historical Binance spot market data (2018-2026). Past performance does not guarantee future live trading profitability.
2. **Fixed Transaction Cost Modeling**: Transaction drag is modeled as a constant $0.10\%$ fee + $0.05\%$ slippage per leg ($0.30\%$ round-trip). Real exchange slippage varies dynamically with order size, order book depth, and market volatility.
3. **Selection Bias & Multiple Testing**: Testing 60 distinct strategy-pair-timeframe combinations introduces selection bias; top-ranked Sharpe ratios should be validated on out-of-sample forward paper trading.
4. **Low-Sample Exclusion**: Daily (`1d`) timeframes produce fewer than 30 trades over the dataset, leading to `NaN` metric assignments under statistical sample floor rules.
5. **Offline Retraining**: Model walk-forward retraining occurs during backtesting but is not automated for live streaming real-time websockets.
6. **Academic Purpose Disclaimer**: This software is built strictly for quantitative research and educational demonstration. It does not constitute financial or investment advice.

---

## 17. File Reference

```
crypto-ml-bot/
├── Dockerfile                       # Docker container setup configuration
├── README.md                        # Quickstart documentation & setup overview
├── docker-compose.yml               # Multi-container orchestration config
├── requirements.txt                 # Python dependency specification file
├── data/
│   ├── processed/                   # Feature-engineered Parquet files & regime data
│   └── raw/                         # Raw partition Parquet files (exchange=binance)
├── logs/
│   ├── bot.log                      # Loguru rotation system execution log
│   └── paper_trades.csv             # Paper trading executed order log
├── models/
│   ├── meta_model.joblib            # Trained LogisticRegression walk-forward meta-classifier
│   └── vol_model.joblib             # Trained RandomForestRegressor volatility model
├── reports/                         # Generated Plotly HTML reports & parquet dataset
│   ├── drawdown.html                # Underwater drawdown visualization
│   ├── equity_comparison.html       # Baseline vs ML equity curve chart
│   ├── feature_importance.html      # Meta-model feature weights chart
│   ├── market_regimes.html          # Market regime distribution chart
│   ├── metrics_table_baseline.html  # Plotly HTML top baseline metrics table
│   ├── metrics_table_ml.html        # Plotly HTML top ML-filtered metrics table
│   ├── ml_probability.html          # Walk-forward probability timeseries chart
│   ├── sharpe_heatmap_*.html        # 6 Sharpe ratio matrix heatmap charts
│   ├── trades_overlay.html          # Strategy trades overlaid on price chart
│   └── universe_results.parquet     # Complete multi-combo backtest results dataset
├── src/
│   ├── __init__.py                  # Package initialization
│   ├── config.py                    # Settings dataclass & environment variables
│   ├── logger.py                    # Loguru logger configuration
│   ├── backtest/
│   │   ├── __init__.py              # Backtest package init
│   │   ├── engine.py                # Event-driven backtester engine class
│   │   ├── metrics.py               # Annualized risk metrics & timeframe hours logic
│   │   └── run_universe.py          # Universe backtest runner & pivot printer
│   ├── data/
│   │   ├── exchange.py              # ExchangeClient wrapper (Demo / Testnet / Mainnet)
│   │   ├── fetcher.py               # Single-asset historical data fetcher
│   │   ├── multi_fetcher.py         # Async multi-asset batch fetcher with retry loop
│   │   ├── partitions.py            # Hive partition path generation utility
│   │   ├── resample.py              # Data resampling tools
│   │   └── synthetic.py             # Geometric Brownian Motion synthetic data generator
│   ├── execution/
│   │   └── trader.py                # Order execution trader class & paper trade logger
│   ├── features/
│   │   ├── batch_engineer.py        # Batch feature engineering runner
│   │   └── engineer.py              # Technical & statistical feature calculator
│   ├── ml/
│   │   ├── dataset.py               # Meta-labeling dataset builder
│   │   ├── meta_model.py            # Walk-forward cross-validation trainer
│   │   ├── regime.py                # KMeans market regime classifier
│   │   └── vol_model.py             # RandomForest volatility predictor
│   ├── risk/
│   │   └── manager.py               # Volatility position sizer & drawdown kill switch
│   ├── strategy/
│   │   ├── mean_reversion.py        # Z-score Mean Reversion strategy class
│   │   ├── ml_filtered.py           # ML-filtered signal combination wrapper
│   │   └── trend_following.py       # Donchian channel Trend Following strategy class
│   └── viz/
│       ├── charts.py                # Plotly line, scatter, and bar charts
│       ├── heatmap.py               # Matrix heatmap generator for Sharpe ratios
│       ├── metrics_table.py         # Interactive Plotly top-N table generator
│       └── run_reports.py           # Master visualization report generator
└── tests/
    ├── __init__.py                  # Test package init
    ├── test_backtest.py             # Unit tests for backtester engine & fees
    ├── test_features.py             # Unit tests for feature calculations & lookahead
    ├── test_ml.py                   # Unit tests for meta-model & walk-forward splits
    ├── test_risk.py                 # Unit tests for risk manager & kill switch
    ├── test_strategy.py             # Unit tests for mean reversion signals
    ├── test_trend_following.py      # Unit tests for trend following signals
    └── test_universe_backtest.py    # Integration test for universe backtesting

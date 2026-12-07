import pandas as pd
import numpy as np
from src.strategy.trend_following import TrendFollowingStrategy

def test_trend_following_generates_long_on_breakout():
    # Build synthetic data where price consolidates then breaks higher after 20 bars
    dates = pd.date_range("2023-01-01", periods=30, freq="1h")
    # First 20 bars price oscillating around 100
    highs = np.full(30, 105.0)
    lows = np.full(30, 95.0)
    closes = np.full(30, 100.0)

    # Bar 25 breaks out to 110
    closes[25] = 110.0
    highs[25] = 112.0

    df = pd.DataFrame({
        "open": closes,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": 1000.0,
    }, index=dates)

    strat = TrendFollowingStrategy(entry_window=20, exit_window=10)
    df_sig = strat.generate_signals(df)

    assert "entry_long" in df_sig.columns
    assert "exit_long" in df_sig.columns
    assert "position" in df_sig.columns

    # Bar 25 close (110) > upper (105 from prior 20 bars), so entry_long is True
    assert bool(df_sig["entry_long"].iloc[25]) is True

def test_trend_following_no_lookahead():
    dates = pd.date_range("2023-01-01", periods=40, freq="1h")
    np.random.seed(42)
    prices = 100.0 + np.cumsum(np.random.randn(40))

    df = pd.DataFrame({
        "open": prices,
        "high": prices + 1.0,
        "low": prices - 1.0,
        "close": prices,
        "volume": 1000.0,
    }, index=dates)

    strat = TrendFollowingStrategy(entry_window=20, exit_window=10)
    df_sig1 = strat.generate_signals(df.iloc[:30])

    # Alter futuristic data at bar 35
    df_altered = df.copy()
    df_altered.iloc[35, df_altered.columns.get_loc("close")] = 999.0
    df_sig2 = strat.generate_signals(df_altered)

    # First 30 bars must produce identical entry/exit/position signals
    pd.testing.assert_series_equal(df_sig1["entry_long"], df_sig2["entry_long"].iloc[:30])
    pd.testing.assert_series_equal(df_sig1["exit_long"], df_sig2["exit_long"].iloc[:30])
    pd.testing.assert_series_equal(df_sig1["position"], df_sig2["position"].iloc[:30])

def test_trend_following_position_state_machine():
    dates = pd.date_range("2023-01-01", periods=50, freq="1h")
    np.random.seed(123)
    prices = 100.0 + np.cumsum(np.random.randn(50))

    df = pd.DataFrame({
        "open": prices,
        "high": prices + 2.0,
        "low": prices - 2.0,
        "close": prices,
        "volume": 1000.0,
    }, index=dates)

    strat = TrendFollowingStrategy(entry_window=20, exit_window=10)
    df_sig = strat.generate_signals(df)

    positions = df_sig["position"].values
    assert set(np.unique(positions)).issubset({0, 1})

    # Check state machine transitions: once entered (1), stays 1 until exit signal
    for i in range(1, len(df_sig)):
        prev_pos = positions[i - 1]
        curr_pos = positions[i]
        entry = df_sig["entry_long"].iloc[i]
        exit_sig = df_sig["exit_long"].iloc[i]

        if prev_pos == 0:
            if entry:
                assert curr_pos == 1
            else:
                assert curr_pos == 0
        elif prev_pos == 1:
            if exit_sig:
                assert curr_pos == 0
            else:
                assert curr_pos == 1

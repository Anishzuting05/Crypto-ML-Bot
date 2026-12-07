import pandas as pd
from src.data.synthetic import generate_synthetic_ohlcv
from src.features.engineer import build_features
from src.strategy.mean_reversion import MeanReversionStrategy
from src.backtest.engine import Backtester

def test_backtest_equity_starts_at_one():
    df_raw = generate_synthetic_ohlcv(seed=42)
    df_feat = build_features(df_raw)
    strat = MeanReversionStrategy()
    df_sig = strat.generate_signals(df_feat)

    backtester = Backtester(fee_rate=0.001, slippage=0.0005)
    result = backtester.run(df_sig)

    assert not result.equity_curve.empty
    assert result.equity_curve.iloc[0] == 1.0

def test_backtest_fee_deduction():
    # Construct a 2-bar synthetic trade
    timestamps = pd.date_range("2023-01-01", periods=4, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0, 101.0],
            "low": [99.0, 99.0, 99.0, 99.0],
            "close": [100.0, 100.0, 100.0, 100.0],
            "volume": [1000, 1000, 1000, 1000],
            "entry_long": [True, False, False, False],
            "exit_long": [False, True, False, False],
        },
        index=timestamps,
    )

    backtester = Backtester(fee_rate=0.001, slippage=0.0005)
    result = backtester.run(df)

    # Since prices stayed flat at 100.0, net return must be strictly negative due to fee+slippage deduction
    assert result.equity_curve.iloc[-1] < 1.0

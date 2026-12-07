import pandas as pd
from src.data.synthetic import generate_synthetic_ohlcv
from src.features.engineer import build_features
from src.strategy.mean_reversion import MeanReversionStrategy

def test_mean_reversion_strategy_signals():
    df_raw = generate_synthetic_ohlcv(seed=42)
    df_feat = build_features(df_raw)

    strat = MeanReversionStrategy(z_entry=-2.0, z_exit=0.0)
    df_sig = strat.generate_signals(df_feat)

    # Check signal condition
    expected_entry = df_feat["z"] < -2.0
    pd.testing.assert_series_equal(df_sig["entry_long"], expected_entry, check_names=False)

    # Check position values are 0 or 1
    assert set(df_sig["position"].unique()).issubset({0, 1})

import numpy as np
import pandas as pd
from src.data.synthetic import generate_synthetic_ohlcv
from src.features.engineer import build_features

def test_features_no_nans():
    df_raw = generate_synthetic_ohlcv(seed=42)
    df_feat = build_features(df_raw)
    assert not df_feat.empty
    assert df_feat.isna().sum().sum() == 0

def test_features_no_lookahead():
    df_raw = generate_synthetic_ohlcv(seed=42)
    df_feat1 = build_features(df_raw)

    # Modify future price (e.g. index 100)
    df_raw_mod = df_raw.copy()
    df_raw_mod.iloc[100, df_raw_mod.columns.get_loc("close")] *= 2.0
    df_feat2 = build_features(df_raw_mod)

    # Past features (up to index 50) must be identical
    past_idx = df_feat1.index[df_feat1.index < df_raw.index[100]]
    pd.testing.assert_frame_equal(df_feat1.loc[past_idx], df_feat2.loc[past_idx])

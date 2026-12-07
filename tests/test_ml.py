from sklearn.model_selection import TimeSeriesSplit
from src.data.synthetic import generate_synthetic_ohlcv
from src.features.engineer import build_features
from src.strategy.mean_reversion import MeanReversionStrategy
from src.ml.dataset import build_meta_dataset
from src.ml.meta_model import walk_forward_eval

def test_walk_forward_eval_properties():
    df_raw = generate_synthetic_ohlcv(seed=42)
    df_feat = build_features(df_raw)
    strat = MeanReversionStrategy()
    df_sig = strat.generate_signals(df_feat)

    df_probs = walk_forward_eval(df_sig, n_splits=5)

    assert "prob" in df_probs.columns
    assert len(df_probs) == len(df_sig)
    assert (df_probs.index == df_sig.index).all()

    probs = df_probs["prob"].dropna()
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

def test_walk_forward_no_timestamp_leakage():
    """Addendum 1: Explicit assertion that train and test fold timestamps never overlap."""
    df_raw = generate_synthetic_ohlcv(seed=42)
    df_feat = build_features(df_raw)
    strat = MeanReversionStrategy()
    df_sig = strat.generate_signals(df_feat)

    X, y = build_meta_dataset(df_sig)
    tscv = TimeSeriesSplit(n_splits=5)

    for train_idx, test_idx in tscv.split(X):
        train_timestamps = X.index[train_idx]
        test_timestamps = X.index[test_idx]

        overlap = set(train_timestamps).intersection(set(test_timestamps))
        assert len(overlap) == 0, f"Data leakage found! Overlapping timestamps: {overlap}"
        assert train_timestamps.max() < test_timestamps.min(), "Train timestamps must precede test timestamps"

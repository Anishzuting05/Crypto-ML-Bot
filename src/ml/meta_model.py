from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.ml.dataset import build_meta_dataset, FEATURE_COLS
from src.logger import logger

def create_meta_pipeline(random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)),
    ])

def train_meta_model(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> Pipeline:
    pipeline = create_meta_pipeline(random_state=random_state)
    pipeline.fit(X, y)
    return pipeline

def walk_forward_eval(df: pd.DataFrame, n_splits: int = 5, random_state: int = 42, horizon: int = 4, save_model: bool = True) -> pd.DataFrame:
    df_out = df.copy()
    df_out["prob"] = 0.0
    df_out["oos_mask"] = False
    X, y = build_meta_dataset(df_out, horizon=horizon)
    
    if len(X) < 50:
        logger.warning(f"Insufficient meta samples ({len(X)} < 50), skipping ML filter.")
        df_out["prob"] = 1.0
        df_out["oos_mask"] = True
        return df_out

    bar_pos = pd.Series(np.arange(len(df_out)), index=df_out.index)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    first_oos_time = None

    for train_idx, test_idx in tscv.split(X):
        if len(test_idx) == 0: continue
        test_times = X.index[test_idx]
        if first_oos_time is None: first_oos_time = test_times[0]
        
        test_start_bar = int(bar_pos.loc[test_times[0]])
        train_bars = bar_pos.loc[X.index[train_idx]].to_numpy()
        purged_mask = (train_bars + horizon) < test_start_bar
        purged_train_idx = train_idx[purged_mask]
        train_times = X.index[purged_train_idx]

        overlap = set(train_times).intersection(set(test_times))
        if len(overlap) > 0:
            raise ValueError(f"Data leakage detected! Overlapping timestamps: {overlap}")
        if len(purged_train_idx) > 0:
            max_train_bar = int(bar_pos.loc[train_times].max())
            if max_train_bar + horizon >= test_start_bar:
                raise ValueError(f"Label leakage detected! max_train_bar={max_train_bar}, horizon={horizon}, test_start_bar={test_start_bar}")

        X_test = X.iloc[test_idx]
        if len(purged_train_idx) == 0:
            probs = np.full(len(X_test), 0.5)
        else:
            X_train, y_train = X.iloc[purged_train_idx], y.iloc[purged_train_idx]
            if len(np.unique(y_train)) < 2:
                probs = np.full(len(X_test), 0.5)
            else:
                pipeline = train_meta_model(X_train, y_train, random_state=random_state)
                probs = pipeline.predict_proba(X_test)[:, 1]
        df_out.loc[test_times, "prob"] = probs

    if first_oos_time is not None:
        df_out.loc[df_out.index >= first_oos_time, "oos_mask"] = True

    if save_model and len(np.unique(y)) >= 2:
        model_dir = Path(__file__).resolve().parent.parent.parent / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        final_pipe = train_meta_model(X, y, random_state=random_state)
        joblib.dump(final_pipe, model_dir / "meta_model.joblib")
    return df_out

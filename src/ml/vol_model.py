from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from src.logger import logger

VOL_FEATURES = ["ret", "rsi_14", "volume_z", "hour"]

def train_vol_model(df: pd.DataFrame, random_state: int = 42) -> RandomForestRegressor:
    df_vol = df.copy()
    df_vol["target_vol"] = df_vol["vol_24"].shift(-1)

    data = df_vol.dropna(subset=VOL_FEATURES + ["target_vol"])
    X = data[VOL_FEATURES]
    y = data["target_vol"]

    rf = RandomForestRegressor(n_estimators=200, random_state=random_state)
    rf.fit(X, y)

    model_dir = Path(__file__).resolve().parent.parent.parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, model_dir / "vol_model.joblib")
    logger.info(f"Saved vol_model.joblib to {model_dir}")

    return rf

def predict_vol(df: pd.DataFrame) -> pd.Series:
    model_path = Path(__file__).resolve().parent.parent.parent / "models" / "vol_model.joblib"
    if not model_path.exists():
        rf = train_vol_model(df)
    else:
        rf = joblib.load(model_path)

    X = df[VOL_FEATURES].fillna(0.0)
    preds = rf.predict(X)
    return pd.Series(preds, index=df.index, name="predicted_vol")

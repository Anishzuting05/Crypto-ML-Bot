import pandas as pd
from tqdm import tqdm
from src.config import MAJOR_PAIRS, TIMEFRAMES_PHASE_1, DATA_START, DATA_END
from src.data.partitions import get_partition_path
from src.features.engineer import build_features
from src.logger import logger

def run_batch_feature_engineering(pairs=MAJOR_PAIRS, timeframes=TIMEFRAMES_PHASE_1, start_year=int(DATA_START[:4]), end_year=int(DATA_END[:4]), overwrite: bool = False):
    years = list(range(start_year, end_year + 1))
    pbar = tqdm(total=len(pairs) * len(timeframes), desc="Batch Feature Engineering")
    for symbol in pairs:
        for tf in timeframes:
            try:
                available_years = [y for y in years if get_partition_path(symbol, tf, y, "raw").exists()]
                if not available_years:
                    pbar.update(1); continue
                if not overwrite and all(get_partition_path(symbol, tf, y, "processed").exists() for y in available_years):
                    pbar.update(1); continue

                raw_parts = [pd.read_parquet(get_partition_path(symbol, tf, y, "raw")) for y in available_years]
                raw_parts = [df for df in raw_parts if not df.empty]
                if not raw_parts:
                    pbar.update(1); continue

                df_full = pd.concat(raw_parts).sort_index()
                df_full = df_full[~df_full.index.duplicated(keep="first")]
                df_feat_full = build_features(df_full)

                for y in available_years:
                    df_year = df_feat_full[df_feat_full.index.year == y]
                    if not df_year.empty:
                        df_year.to_parquet(get_partition_path(symbol, tf, y, "processed"))
            except Exception as e:
                logger.error(f"Error processing features for {symbol} {tf}: {e}")
            pbar.update(1)
    pbar.close()
    logger.info("Batch feature engineering completed.")

if __name__ == "__main__":
    run_batch_feature_engineering(overwrite=True)

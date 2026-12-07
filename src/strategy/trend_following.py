import numpy as np
import pandas as pd

class TrendFollowingStrategy:
    def __init__(self, entry_window: int = 20, exit_window: int = 10):
        self.entry_window = entry_window
        self.exit_window = exit_window

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df_sig = df.copy()

        # Donchian channels, shifted by 1 to prevent lookahead
        upper = df_sig["high"].rolling(self.entry_window).max().shift(1)
        lower = df_sig["low"].rolling(self.exit_window).min().shift(1)

        # Entry: close breaks above the prior N-bar high
        # Exit: close breaks below the prior M-bar low
        entry_long = df_sig["close"] > upper
        exit_long = df_sig["close"] < lower

        # Fill NaN periods with False
        entry_long = entry_long.fillna(False).astype(bool)
        exit_long = exit_long.fillna(False).astype(bool)

        df_sig["entry_long"] = entry_long
        df_sig["exit_long"] = exit_long

        # Position state machine
        positions = np.zeros(len(df_sig), dtype=int)
        in_pos = 0
        for i in range(len(df_sig)):
            if in_pos == 0:
                if entry_long.iloc[i]:
                    in_pos = 1
            else:
                if exit_long.iloc[i]:
                    in_pos = 0
            positions[i] = in_pos

        df_sig["position"] = positions
        return df_sig

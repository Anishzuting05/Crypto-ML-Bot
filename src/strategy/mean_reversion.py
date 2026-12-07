import numpy as np
import pandas as pd

class MeanReversionStrategy:
    def __init__(self, z_entry: float = -2.0, z_exit: float = 0.0):
        self.z_entry = z_entry
        self.z_exit = z_exit

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df_sig = df.copy()
        entry_long = df_sig["z"] < self.z_entry
        exit_long = df_sig["z"] > self.z_exit

        df_sig["entry_long"] = entry_long.astype(bool)
        df_sig["exit_long"] = exit_long.astype(bool)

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

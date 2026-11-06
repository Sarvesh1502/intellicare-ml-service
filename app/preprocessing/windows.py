import numpy as np
import pandas as pd

class SlidingWindowGenerator:
    def __init__(self, sequence_length=12, prediction_horizon=1, patient_col="patient_id", timestamp_col="timestamp", target_col="deterioration"):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.patient_col = patient_col
        self.timestamp_col = timestamp_col
        self.target_col = target_col

    def build(self, df, features):
        df = df.sort_values([self.patient_col, self.timestamp_col])
        X, y, meta = [], [], []
        for pid, g in df.groupby(self.patient_col):
            values = g[features].to_numpy(dtype=np.float32)
            target = g[self.target_col].to_numpy() if self.target_col in g else None
            limit = len(g) - self.sequence_length - self.prediction_horizon + 1
            for i in range(max(0, limit)):
                end = i + self.sequence_length
                X.append(values[i:end])
                if target is not None:
                    y.append(target[end + self.prediction_horizon - 1])
                meta.append({"patient_id": pid, "timestamp": str(g.iloc[end-1][self.timestamp_col])})
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32) if y else None
        return X, y, meta

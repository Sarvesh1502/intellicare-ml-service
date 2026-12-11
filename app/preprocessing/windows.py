"""Sliding-window construction, always inside one patient's chronologically sorted rows.

Two label modes:

``legacy``       (synthetic-v1) the row-level target is already future-looking; the label for a
                 window ending at row e is target[e + horizon]. Kept identical to the original
                 training so v1 results stay reproducible.

``event_state``  (synthetic-v2 and uploaded datasets) the target column is the patient's 0/1
                 deterioration *state*. A window ending at row e is labelled 1 if the state turns
                 1 within the next ``horizon`` rows. Windows whose last row is already in the
                 deteriorated state are excluded (the event is no longer something to predict).
                 Negative windows require the full horizon to be observed (no right-censoring).
"""
import numpy as np
import pandas as pd


class SlidingWindowGenerator:
    def __init__(self, sequence_length=12, prediction_horizon=1, patient_col="patient_id",
                 timestamp_col="timestamp", target_col="deterioration", label_mode="legacy"):
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        if prediction_horizon < 1:
            raise ValueError("prediction_horizon must be at least 1")
        if label_mode not in ("legacy", "event_state"):
            raise ValueError("label_mode must be 'legacy' or 'event_state'")
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.patient_col = patient_col
        self.timestamp_col = timestamp_col
        self.target_col = target_col
        self.label_mode = label_mode

    def build(self, df, features):
        df = df.sort_values([self.patient_col, self.timestamp_col])
        L, H = self.sequence_length, self.prediction_horizon
        X, y, meta = [], [], []
        for pid, g in df.groupby(self.patient_col, sort=True):
            values = g[features].to_numpy(dtype=np.float32)
            target = g[self.target_col].to_numpy() if self.target_col in g else None
            n = len(g)
            stamps = g[self.timestamp_col].astype(str).to_numpy()
            if self.label_mode == "legacy":
                for i in range(max(0, n - L - H + 1)):
                    end = i + L
                    X.append(values[i:end])
                    if target is not None:
                        y.append(target[end + H - 1])
                    meta.append({"patient_id": pid, "timestamp": stamps[end - 1]})
                continue
            if target is None:
                raise ValueError(f"target column '{self.target_col}' is required for event_state labels")
            for e in range(L - 1, n):
                if target[e] == 1:
                    break  # absorbing: once deteriorated, later windows are not prediction targets
                future = target[e + 1:e + 1 + H]
                if future.any():
                    label = 1
                elif len(future) == H:
                    label = 0
                else:
                    continue  # horizon not fully observed and no event seen: censored, skip
                X.append(values[e - L + 1:e + 1])
                y.append(label)
                meta.append({"patient_id": pid, "timestamp": stamps[e]})
        X = np.asarray(X, dtype=np.float32).reshape(-1, L, len(features))
        y = np.asarray(y, dtype=np.float32) if y else None
        return X, y, meta

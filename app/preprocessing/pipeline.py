"""Leakage-safe preprocessing.

* ``forward_fill_within_patient`` is causal (uses only earlier rows of the same patient), so it is
  applied identically to every split and at inference time.
* ``Preprocessor`` fits imputation (median) and standardisation on TRAINING rows only, then
  applies the fitted values to validation, test and inference inputs.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def forward_fill_within_patient(df, feature_columns, patient_col="patient_id", timestamp_col="timestamp"):
    out = df.sort_values([patient_col, timestamp_col]).copy()
    out[feature_columns] = out.groupby(patient_col, sort=False)[feature_columns].ffill()
    return out


class Preprocessor:
    """Fit imputation/scaling parameters on TRAIN only."""

    def __init__(self, feature_columns):
        self.feature_columns = list(feature_columns)
        self.scaler = StandardScaler()
        self.impute_values = None
        self.fitted = False

    def fit(self, train_df):
        x = train_df[self.feature_columns].apply(pd.to_numeric, errors="coerce")
        if x.isna().all().any():
            empty = [c for c in self.feature_columns if x[c].isna().all()]
            raise ValueError(f"Training data has no values for: {', '.join(empty)}")
        self.impute_values = x.median().astype(float)
        self.scaler.fit(x.fillna(self.impute_values))
        self.fitted = True
        return self

    def transform(self, df):
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fitted on training data first.")
        x = df[self.feature_columns].apply(pd.to_numeric, errors="coerce")
        x = x.fillna(self.impute_values)
        return self.scaler.transform(x)

    def transform_frame(self, df):
        out = df.copy()
        out[self.feature_columns] = self.transform(df).astype(np.float32)
        return out

    def fit_transform(self, train_df):
        return self.fit(train_df).transform(train_df)

    def metadata(self):
        if not self.fitted:
            raise RuntimeError("Preprocessor is not fitted")
        return {"feature_columns": self.feature_columns, "impute_values": self.impute_values.tolist(),
                "impute_strategy": "train_median", "mean": self.scaler.mean_.tolist(),
                "scale": self.scaler.scale_.tolist()}

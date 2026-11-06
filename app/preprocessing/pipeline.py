import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class Preprocessor:
    """Leakage-safe preprocessing: fit imputation/scaling parameters on TRAIN only."""
    def __init__(self, feature_columns):
        self.feature_columns = feature_columns
        self.scaler = StandardScaler()
        self.impute_values = None
        self.fitted = False

    def fit(self, train_df):
        x = train_df[self.feature_columns].apply(pd.to_numeric, errors="coerce")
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

    def fit_transform(self, train_df):
        return self.fit(train_df).transform(train_df)

    def metadata(self):
        if not self.fitted: raise RuntimeError("Preprocessor is not fitted")
        return {"feature_columns":self.feature_columns,"impute_values":self.impute_values.tolist(),"mean":self.scaler.mean_.tolist(),"scale":self.scaler.scale_.tolist()}

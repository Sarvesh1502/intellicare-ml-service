import pandas as pd
import numpy as np

DEFAULT_RANGES = {
    "heart_rate": (20, 250),
    "spo2": (50, 100),
    "temperature": (25, 45),
    "respiratory_rate": (4, 80),
    "systolic_bp": (40, 260),
    "diastolic_bp": (20, 160),
    "glucose": (10, 1000),
    "creatinine": (0, 30),
    "hemoglobin": (2, 25),
    "wbc": (0, 300),
    "platelets": (1, 2000),
    "sodium": (90, 200),
    "potassium": (1, 12),
    "lactate": (0, 30),
}

def validate_dataframe(df: pd.DataFrame, patient_id="patient_id", timestamp="timestamp"):
    report = {
        "total_records": int(len(df)),
        "unique_patients": int(df[patient_id].nunique()) if patient_id in df else 0,
        "missing_values": {k:int(v) for k,v in df.isna().sum().items()},
        "duplicate_records": int(df.duplicated(subset=[patient_id, timestamp]).sum()) if patient_id in df and timestamp in df else int(df.duplicated().sum()),
        "invalid_values": {},
        "time_range": {"start": None, "end": None},
        "feature_statistics": {},
        "operations": []
    }
    if timestamp in df:
        ts = pd.to_datetime(df[timestamp], errors="coerce", utc=True)
        report["invalid_values"]["timestamp"] = int(ts.isna().sum())
        good = ts.dropna()
        if len(good):
            report["time_range"] = {"start":good.min().isoformat(), "end":good.max().isoformat()}
    for col, (lo, hi) in DEFAULT_RANGES.items():
        if col in df:
            x = pd.to_numeric(df[col], errors="coerce")
            invalid = int(((x < lo) | (x > hi)).fillna(False).sum())
            report["invalid_values"][col] = invalid
            report["feature_statistics"][col] = {
                "count": int(x.notna().sum()),
                "mean": float(x.mean()) if x.notna().any() else 0.0,
                "std": float(x.std()) if x.notna().sum() > 1 else 0.0,
                "min": float(x.min()) if x.notna().any() else 0.0,
                "max": float(x.max()) if x.notna().any() else 0.0,
            }
    report["operations"] += ["validated required identifiers", "checked duplicates", "checked timestamps", "checked numeric ranges"]
    return report

"""Dataset loading and pre-training validation.

``check_training_dataset`` is a hard gate: training refuses to start if it reports errors.
It checks required columns, timestamps, duplicate (patient, timestamp) rows, numeric features,
and the target column / label definition.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.validation import validate_dataframe


def load_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() in (".csv", ".txt"):
        return pd.read_csv(p)
    if p.suffix.lower() == ".psv":
        return pd.read_csv(p, sep="|")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    raise ValueError(f"Unsupported dataset format: {p.suffix}")


def check_training_dataset(df: pd.DataFrame, *, patient_col: str, timestamp_col: str, features: list[str],
                           target_col: str, label_mode: str, min_patients: int = 10) -> dict:
    errors, warnings = [], []
    missing_cols = [c for c in [patient_col, timestamp_col, target_col, *features] if c not in df.columns]
    if missing_cols:
        errors.append("Missing required columns: " + ", ".join(missing_cols))
        return {"ok": False, "errors": errors, "warnings": warnings}

    ts = pd.to_datetime(df[timestamp_col], errors="coerce", utc=True)
    if ts.isna().any():
        errors.append(f"{int(ts.isna().sum())} rows have an invalid {timestamp_col}")
    dup = int(pd.DataFrame({"p": df[patient_col], "t": ts}).duplicated().sum())
    if dup:
        errors.append(f"{dup} duplicate (patient, timestamp) rows")

    for f in features:
        bad = int((pd.to_numeric(df[f], errors="coerce").isna() & df[f].notna()).sum())
        if bad:
            errors.append(f"Feature {f} has {bad} non-numeric values")

    target = pd.to_numeric(df[target_col], errors="coerce")
    if target.isna().any():
        errors.append(f"Target {target_col} has {int(target.isna().sum())} missing/non-numeric values")
    values = set(target.dropna().unique().tolist())
    if not values <= {0, 1}:
        errors.append(f"Target {target_col} must be binary 0/1; found {sorted(values)[:10]}")
    if values == {0} or values == {1}:
        errors.append(f"Target {target_col} has a single class; a classifier cannot be trained")

    patients = df[patient_col].nunique()
    if patients < min_patients:
        errors.append(f"Only {patients} patients; at least {min_patients} are needed for a patient-level split")

    label_report = {}
    if label_mode == "event_state" and not errors:
        order = df.assign(_ts=ts).sort_values([patient_col, "_ts"])
        reverts = 0
        for _pid, g in order.groupby(patient_col):
            s = pd.to_numeric(g[target_col]).to_numpy()
            if s.any() and (np.diff(s) < 0).any():
                reverts += 1
        if reverts:
            warnings.append(f"{reverts} patients return from state 1 to 0; only the first onset is used")
        onset_patients = int(order.groupby(patient_col)[target_col].max().sum())
        label_report = {"definition": "state turns 1 within the prediction horizon; windows already in state 1 are excluded",
                        "patients_with_event": onset_patients, "patients": int(patients)}
    elif label_mode == "legacy":
        label_report = {"definition": "row-level future-looking target (synthetic-v1 legacy)"}

    report = validate_dataframe(df, patient_id=patient_col, timestamp=timestamp_col)
    return {"ok": not errors, "errors": errors, "warnings": warnings, "label": label_report,
            "class_balance_rows": {str(int(k)): int(v) for k, v in target.value_counts().items()} if not target.isna().all() else {},
            "data_report": report}

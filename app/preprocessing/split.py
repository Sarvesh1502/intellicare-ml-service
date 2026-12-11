import numpy as np


def split_patient_ids(patient_ids, train=0.70, validation=0.15, seed=42):
    """Shuffle unique patient IDs (sorted first, so the result does not depend on row order)."""
    patients = np.array(sorted(set(patient_ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(n * train)
    n_val = int(n * validation)
    ids = (sorted(patients[:n_train].tolist()), sorted(patients[n_train:n_train + n_val].tolist()),
           sorted(patients[n_train + n_val:].tolist()))
    a, b, c = (set(x) for x in ids)
    assert not a & b and not a & c and not b & c, "patient overlap between splits"
    return ids


def patient_level_split(df, patient_col="patient_id", train=0.70, validation=0.15, seed=42, return_ids=False):
    """Split rows so that every patient appears in exactly one partition."""
    tr, va, te = split_patient_ids(df[patient_col].dropna().unique(), train, validation, seed)
    parts = tuple(df[df[patient_col].isin(set(s))].copy() for s in (tr, va, te))
    return (parts, (tr, va, te)) if return_ids else parts

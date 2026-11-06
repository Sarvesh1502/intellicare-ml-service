import numpy as np

def patient_level_split(df, patient_col="patient_id", train=0.70, validation=0.15, seed=42):
    patients = np.array(df[patient_col].dropna().unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(n * train)
    n_val = int(n * validation)
    train_ids = set(patients[:n_train])
    val_ids = set(patients[n_train:n_train+n_val])
    test_ids = set(patients[n_train+n_val:])
    train_df = df[df[patient_col].isin(train_ids)].copy()
    val_df = df[df[patient_col].isin(val_ids)].copy()
    test_df = df[df[patient_col].isin(test_ids)].copy()
    assert not train_ids & val_ids and not train_ids & test_ids and not val_ids & test_ids
    return train_df, val_df, test_df

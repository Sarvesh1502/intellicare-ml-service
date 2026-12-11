"""Synthetic ICU observation generators — the single source of synthetic data.

Both the ML training pipeline and the IntelliCare application (via
GET /datasets/{version}/export) use these functions, so the patients shown in
the app are exactly the patients the models were trained and evaluated on.

synthetic-v1
    Byte-for-byte reproduction of the generator in the original
    ``train_phase3.py`` (kept so the existing v1 artifacts remain reproducible).
    Its label ``synthetic_deterioration`` is a fixed formula of the *observed*
    vitals in the next 3 hours, which makes the task close to trivial.

synthetic-v2 (default)
    Deterioration is driven by a *latent* severity process. Vitals are noisy,
    patient-specific, partially missing evidence of that latent state. The
    event (``deteriorated`` = 1 from onset onwards) happens when the latent
    severity crosses a patient-specific threshold, so the label is NOT a
    formula of the observed vitals. Models have to infer it.

Everything here is synthetic. Nothing is derived from, or validated against,
real patients. It is not clinical evidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

FEATURES = ['heart_rate', 'spo2', 'temperature', 'respiratory_rate', 'systolic_bp', 'diastolic_bp']
PATTERNS = ['stable_low', 'stable_moderate', 'gradual_deterioration', 'rapid_deterioration',
            'recovery', 'noisy_stable', 'fluctuating_risk']
START = pd.Timestamp('2026-01-01T00:00:00Z')


@dataclass
class GeneratorConfig:
    dataset_version: str = 'synthetic-v2'
    seed: int = 42
    patients: int = 300
    hours: int = 72
    missing_rate: float = 0.06          # per-value MCAR missingness (v2 only)
    gap_probability: float = 0.15       # chance a patient has one multi-hour monitoring gap (v2 only)
    features: list = field(default_factory=lambda: list(FEATURES))

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- v1

def generate_v1(seed: int = 42, n_patients: int = 105, hours: int = 72) -> pd.DataFrame:
    """Exact reproduction of train_phase3.generate() (do not modify)."""
    rng = np.random.default_rng(seed)
    rows = []
    patterns = (PATTERNS * ((n_patients + len(PATTERNS) - 1) // len(PATTERNS)))[:n_patients]
    rng.shuffle(patterns)
    for i, pattern in enumerate(patterns, 1):
        pid = f'PT-{i:04d}'
        phase = rng.uniform(0, 2 * np.pi); base_shift = rng.normal(0, 1)
        for t in range(hours):
            x = t / (hours - 1)
            noise = rng.normal(0, 1, 6)
            circ = np.sin(2 * np.pi * t / 24 + phase)
            if pattern == 'stable_low':
                d = 0
            elif pattern == 'stable_moderate':
                d = .35
            elif pattern == 'gradual_deterioration':
                d = max(0, (x - .18) / .82) * 1.25
            elif pattern == 'rapid_deterioration':
                d = max(0, (x - .62) / .38) * 1.7
            elif pattern == 'recovery':
                d = max(0, 1.15 - min(1.0, x / .70) * 1.0)
            elif pattern == 'noisy_stable':
                d = 0
            else:
                d = (math.sin(2 * np.pi * x * 2.4 + phase) + 1) / 2 * 1.05
            hr = 70 + base_shift * 2 + 7 * circ + noise[0] * 1.8 + 34 * d
            spo2 = 98 + 0.3 * circ + noise[1] * 0.35 - 9 * d
            temp = 36.7 + 0.08 * circ + noise[2] * 0.06 + 1.55 * d
            rr = 14 + 1.2 * circ + noise[3] * 0.7 + 13 * d
            sbp = 122 + 3 * circ + noise[4] * 1.5 - 30 * d
            dbp = 78 + 2 * circ + noise[5] * 1.0 - 16 * d
            if pattern == 'noisy_stable':
                hr += rng.normal(0, 5); spo2 += rng.normal(0, 1.0); rr += rng.normal(0, 2); sbp += rng.normal(0, 5)
            rows.append([pid, START + pd.Timedelta(hours=t), hr, spo2, temp, rr, sbp, dbp, pattern])
    df = pd.DataFrame(rows, columns=['patient_id', 'timestamp', *FEATURES, 'pattern'])
    vals = df[FEATURES].to_numpy(float)
    sev = (np.maximum(vals[:, 0] - 95, 0) / 35 + np.maximum(94 - vals[:, 1], 0) / 8 + np.maximum(vals[:, 2] - 37.5, 0) / 1.5
           + np.maximum(vals[:, 3] - 22, 0) / 14 + np.maximum(95 - vals[:, 4], 0) / 30 + np.maximum(60 - vals[:, 5], 0) / 20)
    target = np.zeros(len(df), dtype=int)
    for _pid, gidx in df.groupby('patient_id').groups.items():
        idx = np.array(list(gidx)); s = sev[idx]
        for j, k in enumerate(idx):
            fut = s[j + 1:j + 1 + 3]
            target[k] = int(len(fut) > 0 and (np.max(fut) >= 1.35 or np.mean(fut) >= 1.0))
    df['synthetic_deterioration'] = target
    return df


# --------------------------------------------------------------------------- v2

def _latent_curve(pattern: str, hours: int, rng: np.random.Generator) -> np.ndarray:
    """Latent severity (0 = well, ~1 = deteriorating) for one patient, before noise."""
    t = np.arange(hours, dtype=float)
    if pattern == 'stable_low':
        base = np.full(hours, rng.uniform(0.0, 0.15))
    elif pattern == 'stable_moderate':
        base = np.full(hours, rng.uniform(0.3, 0.55))
    elif pattern == 'noisy_stable':
        base = np.full(hours, rng.uniform(0.05, 0.3))
    elif pattern == 'gradual_deterioration':
        onset = rng.uniform(6, hours * 0.6); slope = rng.uniform(0.018, 0.045)
        base = 0.1 + np.maximum(0.0, t - onset) * slope
    elif pattern == 'rapid_deterioration':
        onset = rng.uniform(hours * 0.3, hours * 0.85); slope = rng.uniform(0.12, 0.3)
        base = 0.12 + np.maximum(0.0, t - onset) * slope
    elif pattern == 'recovery':
        start = rng.uniform(0.75, 1.0); rate = rng.uniform(0.02, 0.05)
        base = np.maximum(0.1, start - t * rate)
    else:  # fluctuating_risk
        period = rng.uniform(14, 30); amp = rng.uniform(0.25, 0.55); phase = rng.uniform(0, 2 * np.pi)
        base = 0.45 + amp * np.sin(2 * np.pi * t / period + phase)
    # slow AR(1) perturbation of the latent state itself
    ar = np.zeros(hours); e = rng.normal(0, 0.04, hours)
    for k in range(1, hours):
        ar[k] = 0.85 * ar[k - 1] + e[k]
    return np.clip(base + ar, 0.0, 2.5)


def generate_v2(cfg: GeneratorConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (observations, patients).

    observations: patient_id, timestamp, six vitals (may be NaN), deteriorated (0/1 state)
    patients:     patient_id, age, sex, trajectory_class, event_onset_hour (NaN if none)
    """
    rng = np.random.default_rng(cfg.seed)
    n, hours = cfg.patients, cfg.hours
    patterns = (PATTERNS * ((n + len(PATTERNS) - 1) // len(PATTERNS)))[:n]
    rng.shuffle(patterns)
    obs_rows, patient_rows = [], []
    for i, pattern in enumerate(patterns, 1):
        pid = f'SYN2-{i:04d}'
        age = int(rng.integers(21, 90)); sex = 'F' if rng.random() < 0.5 else 'M'
        latent = _latent_curve(pattern, hours, rng)
        # The event threshold is patient-specific and unobserved.
        threshold = rng.normal(1.0, 0.12)
        crossed = np.nonzero(latent >= threshold)[0]
        onset = int(crossed[0]) if len(crossed) else None
        # The event is an absorbing state in this simulation.
        state = np.zeros(hours, dtype=int)
        if onset is not None:
            state[onset:] = 1
        # Patient-specific physiology: baselines and how strongly each vital responds.
        base = np.array([rng.normal(76, 7), rng.normal(97.5, 0.8), rng.normal(36.8, 0.2),
                         rng.normal(15, 1.5), rng.normal(122, 9), rng.normal(76, 6)])
        gain = np.array([30, -7, 1.4, 11, -26, -14]) * rng.uniform(0.55, 1.35, 6)
        noise_sd = np.array([3.0, 0.7, 0.12, 1.3, 4.0, 3.0]) * (1.8 if pattern == 'noisy_stable' else 1.0)
        phase = rng.uniform(0, 2 * np.pi)
        gap = None
        if rng.random() < cfg.gap_probability:
            g0 = int(rng.integers(0, hours - 4)); gap = (g0, g0 + int(rng.integers(2, 5)))
        for t in range(hours):
            circ = math.sin(2 * math.pi * t / 24 + phase)
            v = base + gain * latent[t] + np.array([5, 0.3, 0.1, 1.0, 3, 2]) * circ + rng.normal(0, 1, 6) * noise_sd
            v = np.clip(v, [30, 70, 34, 6, 60, 30], [200, 100, 42, 50, 220, 130])
            vals = np.array([round(v[0], 1), round(v[1], 1), round(v[2], 2),
                             round(v[3], 1), round(v[4], 1), round(v[5], 1)], dtype=float)
            miss = rng.random(6) < cfg.missing_rate
            vals[miss] = np.nan
            if gap and gap[0] <= t < gap[1]:
                vals[:] = np.nan
            obs_rows.append([pid, START + pd.Timedelta(hours=t), *vals.tolist(), int(state[t])])
        patient_rows.append([pid, age, sex, pattern, onset, round(float(threshold), 3)])
    obs = pd.DataFrame(obs_rows, columns=['patient_id', 'timestamp', *FEATURES, 'deteriorated'])
    pats = pd.DataFrame(patient_rows, columns=['patient_id', 'age', 'sex', 'trajectory_class', 'event_onset_hour', 'latent_threshold'])
    return obs, pats


def generate(version: str = 'synthetic-v2', **overrides):
    """Unified entry point used by training and by the export endpoint.

    Returns (observations, patients, meta). For v1 the patients frame is derived from the rows.
    """
    if version == 'synthetic-v1':
        df = generate_v1()
        pats = (df.groupby('patient_id', sort=True)['pattern'].first().rename('trajectory_class').reset_index())
        pats['age'] = None; pats['sex'] = None; pats['event_onset_hour'] = None
        meta = {'dataset_version': 'synthetic-v1', 'seed': 42, 'patients': 105, 'hours': 72,
                'target_column': 'synthetic_deterioration', 'label_semantics': 'legacy_row_label',
                'features': list(FEATURES)}
        return df, pats, meta
    if version.startswith('synthetic-v2'):
        cfg = GeneratorConfig(dataset_version=version, **overrides)
        obs, pats = generate_v2(cfg)
        meta = {**cfg.to_dict(), 'target_column': 'deteriorated', 'label_semantics': 'event_state'}
        return obs, pats, meta
    raise ValueError(f'Unknown synthetic dataset version: {version}')

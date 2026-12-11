"""End-to-end experiment: validate -> patient split -> train-only preprocessing -> windows ->
5 models -> validation-tuned thresholds -> held-out test evaluation -> artifacts + manifest.

Artifacts are written to a staging directory and only promoted to ``<artifact_root>/<version>/``
when every requested model has finished, so a failed run never leaves a half-written model set.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.data.adapter import check_training_dataset, load_table
from app.data.generator import FEATURES, generate
from app.evaluation.metrics import evaluate, tune_threshold
from app.explainability.shap_utils import explain, global_importance
from app.models.baselines import make_logistic, make_random_forest
from app.preprocessing.features import aggregate, aggregate_names
from app.preprocessing.pipeline import Preprocessor, forward_fill_within_patient
from app.preprocessing.split import patient_level_split
from app.preprocessing.windows import SlidingWindowGenerator

ALL_MODELS = ["logistic_regression", "random_forest", "lstm", "gru", "lstm_attention"]
DISPLAY = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "lstm": "LSTM",
           "gru": "GRU", "lstm_attention": "LSTM-Attention"}
SCIENTIFIC_LABEL = "Synthetic-data experiment — not clinical evidence."


@dataclass
class ExperimentConfig:
    dataset_version: str = "synthetic-v2"
    source: str = "synthetic"             # synthetic | file
    path: str | None = None               # for source=file
    generator: dict = field(default_factory=dict)
    patient_col: str = "patient_id"
    timestamp_col: str = "timestamp"
    features: list = field(default_factory=lambda: list(FEATURES))
    target_col: str = "deteriorated"
    label_mode: str = "event_state"
    forward_fill: bool = True
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    seed: int = 42
    sequence_length: int = 12
    prediction_horizon: int = 6
    models: list = field(default_factory=lambda: list(ALL_MODELS))
    deep: dict = field(default_factory=lambda: {"hidden_size": 32, "num_layers": 2, "dropout": 0.2,
                                                "learning_rate": 1e-3, "batch_size": 128, "epochs": 20,
                                                "patience": 4})
    random_forest: dict = field(default_factory=lambda: {"n_estimators": 180, "max_depth": 10, "min_samples_leaf": 2})
    artifact_root: str = "artifacts"
    shap_sample: int = 400

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        cfg = cls(**known)
        from app.versions import check_format, check_generator_version
        if cfg.source == "synthetic":
            check_generator_version(cfg.dataset_version)
        else:
            check_format(cfg.dataset_version, "dataset version")
        bad = [m for m in cfg.models if m not in ALL_MODELS]
        if bad:
            raise ValueError(f"Unknown models: {bad}")
        if not 2 <= int(cfg.sequence_length) <= 72:
            raise ValueError("sequence_length must be between 2 and 72")
        if not 1 <= int(cfg.prediction_horizon) <= 48:
            raise ValueError("prediction_horizon must be between 1 and 48")
        return cfg


def library_versions():
    """Versions that determine whether saved artifacts can be loaded faithfully."""
    import platform
    import sklearn
    out = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}
    for mod in ("torch", "shap"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _load(cfg: ExperimentConfig):
    if cfg.source == "synthetic":
        df, patients, meta = generate(cfg.dataset_version, **cfg.generator)
        return df, meta
    if cfg.source == "file":
        if not cfg.path:
            raise ValueError("path is required for source=file")
        return load_table(cfg.path), {"dataset_version": cfg.dataset_version, "path": cfg.path}
    raise ValueError("source must be 'synthetic' or 'file'")


def _check_both_classes(name, y):
    if y is None or len(y) == 0:
        raise ValueError(f"{name} split produced no windows; check sequence_length/horizon against series length")
    if len(np.unique(y)) < 2:
        raise ValueError(f"{name} split contains a single class; evaluation would be meaningless")


# ----------------------------------------------------------------------------- deep models

def _train_torch(model, Xtr, ytr, Xv, yv, hp, log):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32)))
    g = torch.Generator().manual_seed(0)
    dl = DataLoader(ds, batch_size=int(hp["batch_size"]), shuffle=True, generator=g)
    opt = torch.optim.Adam(model.parameters(), lr=float(hp["learning_rate"]))
    pos_weight = torch.tensor([(len(ytr) - ytr.sum()) / max(ytr.sum(), 1)], dtype=torch.float32)
    loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)  # class-weighted for imbalance
    best, best_state, bad, ep = float("inf"), None, 0, 0
    for ep in range(int(hp["epochs"])):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            out = model(xb)
            l = loss(out, yb)
            l.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(loss(model(torch.from_numpy(Xv)), torch.from_numpy(yv.astype(np.float32))))
        log(f"  epoch {ep + 1}: val_loss={vl:.4f}")
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= int(hp["patience"]):
            break
    model.load_state_dict(best_state)
    return ep + 1, best


def _torch_probs(model, X, attention=False):
    import torch
    model.eval()
    with torch.no_grad():
        if attention:
            z, w = model(torch.from_numpy(X), True)
            return torch.sigmoid(z).numpy(), w.numpy()
        return torch.sigmoid(model(torch.from_numpy(X))).numpy(), None


def _make_deep(kind, n_features, hp):
    from app.models.sequence import LSTMClassifier, GRUClassifier
    from app.models.attention import TemporalAttentionLSTM
    args = (n_features, int(hp["hidden_size"]), int(hp["num_layers"]), float(hp["dropout"]))
    return {"lstm": LSTMClassifier, "gru": GRUClassifier, "lstm_attention": TemporalAttentionLSTM}[kind](*args)


# ----------------------------------------------------------------------------- main entry

def run_experiment(config: dict | ExperimentConfig, log=print) -> dict:
    cfg = config if isinstance(config, ExperimentConfig) else ExperimentConfig.from_dict(config)
    run_id = f"RUN-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    _seed_all(cfg.seed)
    log(f"[{run_id}] loading {cfg.dataset_version} ({cfg.source})")
    df, data_meta = _load(cfg)
    report = check_training_dataset(df, patient_col=cfg.patient_col, timestamp_col=cfg.timestamp_col,
                                    features=cfg.features, target_col=cfg.target_col, label_mode=cfg.label_mode)
    if not report["ok"]:
        raise ValueError("Dataset validation failed: " + "; ".join(report["errors"]))
    df = df.copy()
    df[cfg.timestamp_col] = pd.to_datetime(df[cfg.timestamp_col], utc=True)
    df[cfg.target_col] = pd.to_numeric(df[cfg.target_col]).astype(int)

    (tr, va, te), ids = patient_level_split(df, cfg.patient_col, cfg.train_fraction, cfg.validation_fraction,
                                            cfg.seed, return_ids=True)
    log(f"  patients: train={len(ids[0])} validation={len(ids[1])} test={len(ids[2])}")
    if cfg.forward_fill:
        tr, va, te = (forward_fill_within_patient(x, cfg.features, cfg.patient_col, cfg.timestamp_col) for x in (tr, va, te))
    pre = Preprocessor(cfg.features).fit(tr)  # TRAIN ONLY
    tr, va, te = (pre.transform_frame(x) for x in (tr, va, te))
    wg = SlidingWindowGenerator(cfg.sequence_length, cfg.prediction_horizon, cfg.patient_col, cfg.timestamp_col,
                                cfg.target_col, cfg.label_mode)
    (Xtr, ytr, _), (Xv, yv, _), (Xte, yte, mte) = (wg.build(x, cfg.features) for x in (tr, va, te))
    for name, y in (("train", ytr), ("validation", yv), ("test", yte)):
        _check_both_classes(name, y)
    log(f"  windows: train={len(ytr)} (pos {int(ytr.sum())}) val={len(yv)} (pos {int(yv.sum())}) test={len(yte)} (pos {int(yte.sum())})")

    root = Path(cfg.artifact_root)
    staging = root / f".staging-{run_id}"
    staging.mkdir(parents=True, exist_ok=True)
    names = aggregate_names(cfg.features)
    env = library_versions()
    Atr, Av, Ate = aggregate(Xtr), aggregate(Xv), aggregate(Xte)
    bg_mean = Atr.mean(0)
    rng = np.random.default_rng(cfg.seed)
    shap_idx = rng.choice(len(Ate), size=min(cfg.shap_sample, len(Ate)), replace=False)
    results = []
    try:
        for kind in cfg.models:
            t0 = time.time()
            log(f"training {kind}")
            entry = {"model": kind, "display_name": DISPLAY[kind], "version": cfg.dataset_version, "status": "COMPLETED"}
            if kind in ("logistic_regression", "random_forest"):
                model = make_logistic(cfg.seed) if kind == "logistic_regression" else make_random_forest(cfg.seed, **cfg.random_forest)
                model.fit(Atr, ytr)
                pv, pt = model.predict_proba(Av)[:, 1], model.predict_proba(Ate)[:, 1]
                th = tune_threshold(yv, pv)
                metrics = evaluate(yte, pt, th)
                joblib.dump({"model": model, "features": cfg.features, "sequence_length": cfg.sequence_length,
                             "prediction_horizon": cfg.prediction_horizon, "impute_values": pre.impute_values.tolist(),
                             "mean": pre.scaler.mean_.tolist(), "scale": pre.scaler.scale_.tolist(),
                             "shap_background_mean": bg_mean.tolist(), "library_versions": env}, staging / f"{kind}.joblib")
                try:
                    vals, base, units = explain(kind, model, Ate[shap_idx], bg_mean)
                    entry["explanation"] = {"type": "SHAP", "units": units, "base_value": base,
                                            "global": global_importance(vals, names),
                                            "windows": int(len(shap_idx))}
                except ImportError:
                    entry["explanation"] = {"type": "SHAP", "error": "shap package not installed in the training environment"}
                entry.update(hyperparameters={k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                                              for k, v in model.get_params().items()}, epochs=1)
                artifact = f"{kind}.joblib"
            else:
                import torch
                hp = dict(cfg.deep)
                model = _make_deep(kind, len(cfg.features), hp)
                epochs, best_val = _train_torch(model, Xtr, ytr, Xv, yv, hp, log)
                att = kind == "lstm_attention"
                pv, _ = _torch_probs(model, Xv, att)
                pt, w = _torch_probs(model, Xte, att)
                th = tune_threshold(yv, pv)
                metrics = evaluate(yte, pt, th)
                torch.save({"state_dict": model.state_dict(), "features": cfg.features, "sequence_length": cfg.sequence_length,
                            "prediction_horizon": cfg.prediction_horizon, "hidden_size": hp["hidden_size"],
                            "num_layers": hp["num_layers"], "dropout": hp["dropout"]}, staging / f"{kind}.pt")
                if att:
                    from app.explainability.attention import mean_attention
                    entry["explanation"] = {"type": "temporal_attention", "global": mean_attention(w)}
                else:
                    entry["explanation"] = {"type": "none", "note": "No feature attribution is provided for this sequence model."}
                entry.update(hyperparameters=hp, epochs=epochs, best_validation_loss=best_val)
                artifact = f"{kind}.pt"
            entry.update(metrics=metrics, artifact=artifact, training_seconds=round(time.time() - t0, 3))
            log(f"  {kind}: threshold={th:.2f} f1={metrics['f1']:.3f} roc_auc={metrics['roc_auc']:.3f}")
            results.append(entry)

        manifest = {
            "manifest_version": 2, "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_id": cfg.dataset_version, "data_source": cfg.source, "data_meta": data_meta,
            "seed": cfg.seed, "patients": int(df[cfg.patient_col].nunique()), "records": int(len(df)),
            "features": cfg.features, "aggregate_feature_names": names, "target_column": cfg.target_col,
            "label_semantics": cfg.label_mode, "sequence_length": cfg.sequence_length,
            "input_window_hours": cfg.sequence_length, "prediction_horizon": cfg.prediction_horizon,
            "prediction_horizon_hours": cfg.prediction_horizon,
            "split_counts": {"train": len(ids[0]), "validation": len(ids[1]), "test": len(ids[2])},
            "split_patient_ids": {"train": ids[0], "validation": ids[1], "test": ids[2]},
            "window_counts": {"train": int(len(ytr)), "validation": int(len(yv)), "test": int(len(yte)),
                              "train_positive": int(ytr.sum()), "validation_positive": int(yv.sum()),
                              "test_positive": int(yte.sum())},
            "validation": {k: v for k, v in report.items() if k != "data_report"} | {"data_report": report["data_report"]},
            "preprocessing": {"features": cfg.features, **pre.metadata(), "forward_fill": cfg.forward_fill,
                              "fit_scope": "TRAIN_ONLY", "shap_background_mean": bg_mean.tolist()},
            "config": asdict(cfg), "results": results, "scientific_label": SCIENTIFIC_LABEL,
            "library_versions": env,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float), encoding="utf-8")
        target = root / cfg.dataset_version
        if target.exists():
            backup = root / f".previous-{cfg.dataset_version}-{run_id}"
            target.rename(backup)
            shutil.rmtree(backup, ignore_errors=True)
        staging.rename(target)
        log(f"[{run_id}] artifacts written to {target}")
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

"""Temporal attention weights (LSTM + Temporal Attention only).

Attention weights show how the model weighted each time step of the input window when forming its
context vector. They are NOT SHAP values, they do not attribute the score to individual vital signs,
and they are not causal explanations.
"""
import numpy as np


def attention_payload(weights):
    return [{"timestep": i, "weight": float(w)} for i, w in enumerate(weights)]


def mean_attention(weight_matrix):
    """Model-level view: average attention per time step over many windows (rows sum to 1)."""
    w = np.asarray(weight_matrix, dtype=float)
    return {"mean": w.mean(0).tolist(), "std": w.std(0).tolist(), "windows": int(w.shape[0])}

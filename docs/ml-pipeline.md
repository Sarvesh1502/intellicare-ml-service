# IntelliCare ML Pipeline

See README.md for the full description. Summary:

1. **Data** — `app/data/generator.py` (synthetic-v1 legacy, synthetic-v2 default) or a CSV/PSV/Parquet file.
2. **Validation gate** — `app/data/adapter.py`: required columns, valid unique timestamps per patient, numeric
   features, binary two-class target. Training stops on any error; nothing is silently discarded.
3. **Patient-level split** — seeded, sorted-then-shuffled patient IDs; disjointness asserted.
4. **Preprocessing** — causal forward-fill within each patient; median imputation and standardisation fitted on
   training patients only, then applied to validation, test and inference inputs.
5. **Windows** — configurable `sequence_length` and `prediction_horizon`; built inside each patient.
6. **Models** — LR and RF on aggregated window features (mean, std, last, slope); LSTM, GRU and
   LSTM-Attention on the sequences; class-weighted losses for imbalance.
7. **Thresholds** — maximise F1 on validation; the test set is evaluated once.
8. **Evaluation** — accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC, Brier, confusion matrix,
   ROC/PR curves, calibration.
9. **Artifacts** — `artifacts/<version>/` with `manifest.json` (preprocessing, split IDs, metrics, explanations,
   config) written to a staging directory and promoted only when every model succeeded.
10. **Explainability** — SHAP for LR/RF (per prediction and mean |SHAP| over test windows); temporal attention
    for LSTM-Attention. Different techniques; neither is causal.

Scientific status: synthetic data only — not clinical evidence.

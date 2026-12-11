# Experimental Protocol

1. Register the authorized dataset and version.
2. Freeze the feature list available in that dataset.
3. Generate a validation report before preprocessing.
4. Split patients into train/validation/test using a fixed seed.
5. Fit imputation/scaling only on training patients.
6. Generate windows independently inside each patient partition.
7. Train Logistic Regression and Random Forest baselines.
8. Train LSTM, GRU and LSTM-Attention with early stopping.
9. Tune the decision threshold on validation data only.
10. Evaluate once on the held-out test patients.
11. Report sensitivity/recall and specificity alongside ROC-AUC, PR-AUC and Brier score.
12. Save preprocessing metadata, feature list, hyperparameters, metrics and artifact version.
13. Mark the model ACTIVE only after the validation gate is satisfied.

# IntelliCare ML Pipeline

## Dataset
Only authorized research data is permitted. The adapter contract supports CSV, Parquet and database tables.

## Validation
The validator reports record count, patient count, missing values, duplicates, invalid clinical ranges, time range and feature statistics. It does not silently discard records.

## Preprocessing
Timestamp normalization, patient/time sorting, duplicate handling, missing-value analysis/imputation, justified outlier handling, resampling, training-only normalization and sliding windows.

## Split
Patients, not rows, are split into train/validation/test sets. The split module asserts zero patient overlap.

## Models
Logistic Regression and Random Forest are baseline comparators. Deep models include LSTM, GRU and LSTM + temporal attention.

## Evaluation
Accuracy, precision, recall/sensitivity, specificity, F1, ROC-AUC, PR-AUC, confusion matrix, Brier score and calibration data are supported.

## Explainability
Attention models expose timestep attention weights. SHAP can be added where technically appropriate.

## Scientific status
No model is ACTIVE until it has actually been trained and validated on an authorized dataset.

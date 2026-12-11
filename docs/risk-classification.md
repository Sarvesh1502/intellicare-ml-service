# Risk classification (model-specific)

## Where the thresholds come from (verified)
Each model's decision threshold is stored in `artifacts/<version>/manifest.json` (synthetic-v1 values below) (`results[i].metrics.threshold`). It was produced by `train_phase3.threshold()`: scan 0.10 … 0.90 in steps of 0.01 and keep the value that maximises **F1 on the validation set** (15 synthetic patients, 870 windows; ties resolve to the lowest value). Evaluation then applies `prediction = (score >= threshold)`, which produced each model's reported confusion matrix. The service reads these values from the manifest; **nothing is hard-coded and no model weight was touched.**
`configs/config.yaml` (threshold 0.50, hidden size 64, 30 epochs) is a generic template that the real training script does not read; its 0.50 is **not** a model threshold.

| Model | Decision threshold *t* (HIGH from) | MODERATE from (0.5 × *t*) |
|---|---|---|
| Logistic Regression | 0.70 | 0.35 |
| Random Forest | 0.56 | 0.28 |
| LSTM | 0.83 | 0.415 |
| GRU | 0.66 | 0.33 |
| LSTM + Temporal Attention | 0.86 | 0.43 |

## Interpretation
| Level | Rule | Meaning |
|---|---|---|
| **HIGH** | score ≥ *t* | The model's own positive prediction (identical to the rule behind its reported metrics). |
| **MODERATE** | 0.5·*t* ≤ score < *t* | "Watch" band: below the model's decision cutoff but not low. |
| **LOW** | score < 0.5·*t* | Well below the model's cutoff. |
A score exactly equal to a boundary belongs to the higher level. Each response also returns `decision_threshold` and `moderate_threshold` so a client can show the exact cutoffs used.

## What is and is not established
* **HIGH = score ≥ *t* is evidence-based** (it is the trained model's recorded decision rule).
* **The MODERATE band (fraction 0.5, `MODERATE_BAND_FRACTION` in `app/inference/risk.py`) is a design choice of this service.** It is not derived from data, not tuned, and not clinically validated. Change it deliberately if you want a different watch band; the unit tests reference the constant.
* Scores are uncalibrated outputs of class-weighted models trained on **synthetic** data whose labels are a formula of the input vitals. These levels are **not** a clinical alert policy, are not diagnostic, and say nothing about real patients. Different models give different levels for the same patient by design, because their score scales differ.
* Replaces the earlier shared 0.30 / 0.70 cutoffs, which ignored the per-model thresholds (e.g. an LSTM score of 0.76 was "HIGH" although the LSTM's own threshold is 0.83; it is now "MODERATE").

## Observation ordering (related fix)
`/predict` now validates every timestamp (ISO 8601 date-time; date-only rejected), rejects duplicate instants and mixed timezone-aware/naive timestamps with HTTP 422 (nothing is silently dropped), sorts chronologically and scores the **12 most recent** observations oldest→newest, as in training. The response reports `window_start` / `window_end`. Spacing between observations is not validated (the models were trained on hourly data).

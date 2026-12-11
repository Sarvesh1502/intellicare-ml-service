# IntelliCare Local ML Service — Verification Report

**Verification date:** 2026-10-24  
**Build:** local hardening copy based on `IntelliCare_Local_ML_Deployment.zip`  
**Dataset/artifacts:** `synthetic-v1`  
**Scope:** static artifact inspection, API regression checks, inference smoke tests. This report does not claim clinical validation or hosted integration.

## Outcome

- Health/readiness: PASS; all five trained artifacts load.
- Inference: PASS; all five models return a score between 0 and 1 on the 12-observation synthetic smoke input.
- Repeatability: PASS; repeated identical test payloads produced identical risk scores per model in the regression environment.
- Request validation: PASS for empty/short series, unsupported model, and missing feature. Empty/short/unknown-model requests now return actionable HTTP 422 responses.
- Split audit: PASS; train/validation/test patient IDs are disjoint.
- Full test suite after hardening: **11 passed**.

## Hardening included in this copy

`app/main.py` now checks model allowlist, non-empty and minimum-length series, and required feature keys before inference. It maps input-related value errors to 422 and unexpected prediction exceptions to a generic 500 response rather than exposing internal exception details. Regression tests were added in `tests/test_api_regression.py`.

Null values are accepted as missing measurements, consistent with the existing normalization's imputation behavior. Missing feature keys are rejected. JSON `NaN`/`Infinity` are not valid standard JSON and are not treated as legitimate vital signs.

## Scientific and interpretation limitations

- The artifact manifest describes **105 synthetic patients**, 7,560 records, and six features; the patient split reports 73 train, 15 validation, and 17 test patients.
- Zero patient overlap was found across the three split sets.
- Reported evaluation metrics are results on this synthetic benchmark only. They are not evidence of performance on real clinical populations.
- The saved model thresholds vary by model. The current API `_level()` function still uses shared cutoffs of 0.30 and 0.70. The prediction score is returned, but risk-level semantics may therefore disagree with each experiment's saved threshold. This was intentionally not changed without establishing whether those thresholds are binary decision thresholds or intended alert boundaries.
- Attention weights are not causal explanations. SHAP coverage and interpretation should be described per model; the sequence models LSTM/GRU do not currently provide feature contributions in the inference response.
- This is an experimental research service, not a medical device or care recommendation system.

## Deployment status

This is a **corrected verification copy**, not an automatic edit to the user's local working directory. No hosted service was modified. Hosted IntelliCare remains separate from localhost unless a secured, externally reachable service is explicitly deployed and integrated.

## Suggested acceptance gates before any real-world use

1. Resolve model-specific threshold and risk-level policy.
2. Validate on an appropriately governed, representative real-world dataset, with privacy and clinical oversight.
3. Confirm explanations, monitoring, authentication, authorization, transport security, audit logs, and operational controls for any externally exposed deployment.

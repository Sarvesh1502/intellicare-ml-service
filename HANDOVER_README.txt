INTELLICARE LOCAL ML SERVICE — HANDOVER
Build: hardened verification package | Date: 2026-10-24

START (Windows PowerShell)
1. Extract this ZIP.
2. Open the extracted intellicare-final folder in VS Code.
3. In Terminal:
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   python -m pip install -r requirements-dev.txt
   python -m pytest -v
   uvicorn app.main:app --host 127.0.0.1 --port 8000
4. Open http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs
5. Use POST /predict with >=12 observations and the six features listed in artifacts/manifest.json.

VERIFICATION
The packaged hardening regression suite was run in its build environment: 11 passed.
The five bundled model artifacts loaded and all five returned deterministic scores on the repeated synthetic smoke request. Patient split IDs were disjoint (73 train / 15 validation / 17 test).
Run the tests again in your own environment before accepting the handover.

SCOPE / IMPORTANT LIMITS
- This ZIP is a local experimental research service. It uses synthetic-v1 data, not a clinical model.
- Prediction scores and LOW/MODERATE/HIGH labels are not real patient assessments or clinical evidence.
- No real patient data; no production/medical-use approval.
- No hosted IntelliCare changes are included. A local 127.0.0.1 endpoint is not reachable by the hosted site.
- RESOLVED (round 2): risk_level now uses each model's own manifest threshold (HIGH >= threshold; MODERATE >= 0.5*threshold; else LOW) - see docs/risk-classification.md. The 0.5 watch-band fraction is a documented design choice, not clinically validated. Observations are now ordered chronologically with timestamp validation (duplicates/malformed -> HTTP 422).
- Attention weights are not causal explanations; explanation coverage differs by model.

CONTENTS
app/                 FastAPI service and validation
artifacts/            Five trained model artifacts and manifest
tests/                Regression and pipeline tests
configs/, docs/       Experiment and pipeline documentation
LOCAL_VERIFICATION_REPORT.md  Detailed scope, checks, limitations
HANDOVER_README.txt   This quick-start guide

HANDOVER STATEMENT
This package is prepared and tested as a local experimental ML service. It is not a claim of clinical validation, production hardening, or integration with the hosted IntelliCare application.

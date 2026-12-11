# IntelliCare ML Service — local deployment

This starts the existing FastAPI inference service and loads the bundled trained artifacts. It does not retrain models and does not change the hosted IntelliCare app.

## Windows / PowerShell
1. Extract this folder to a local writable path, e.g. `D:\major\intellicare-final`.
2. Install 64-bit Python 3.12 and ensure `py -3.12` works.
3. Open PowerShell in the extracted `intellicare-final` folder.
4. Run `Set-ExecutionPolicy -Scope Process Bypass` if script execution is blocked.
5. Run `./start_local.ps1`. The first run creates `.venv` and installs requirements; this needs internet and may take a while due to PyTorch.
6. Open `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/docs`.

Expected readiness: HTTP 200 with `ok: true`, status `EXPERIMENTAL`, and the configured model list loaded. If `ok` is false, read the returned `error`; do not wire the service into application traffic.

## Safety and integration boundary
- Service binds to loopback only. Do not bind to `0.0.0.0` or expose this research endpoint publicly without authentication, TLS, rate limiting, and privacy review.
- Hosted Hatchable cannot reach a developer's `127.0.0.1`. A local-only endpoint therefore cannot serve live hosted traffic.
- Keep IntelliCare in demo mode until a separately hosted, secured, reachable endpoint has passed acceptance tests. Do not put API keys in frontend code.
- Predictions are synthetic experimental outputs, not clinical advice or validated medical decision support.

## API
- `GET /health`
- `GET /experiments`
- `POST /validate`
- `POST /predict`

Use `/docs` for the request schemas. `/predict` expects `patient_id`, `timestamp`, `model`, and `time_series` with timestamped feature dictionaries. Use only the feature names and history length supported by the trained artifact preprocessing contract.

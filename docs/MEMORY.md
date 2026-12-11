# Memory requirements and Render instance size

**Status: the ML service's memory requirement is NOT yet measured with PyTorch, SHAP and FastAPI loaded.
No Render plan has been verified. Do not assume the free plan works.**

Render web-service plans relevant here (Render docs, compute plans, checked 11 Dec 2026):

| Plan ID | CPU | RAM |
|---|---|---|
| `free` | 0.1 | 512 MB (sleeps after 15 min idle; ephemeral disk) |
| `0.5c-512mb` (formerly Starter) | 0.5 | 512 MB |
| `1c-2g` (formerly Standard) | 1 | 2 GB |

## What has been measured (build machine, Python 3.13, scikit-learn 1.9.1, no torch/shap/fastapi)

`python scripts/measure_memory.py --version synthetic-v1`:

| Stage | RSS |
|---|---|
| Python interpreter | 14 MB |
| numpy + pandas + scikit-learn | 134 MB |
| + Logistic Regression and Random Forest artifacts (synthetic-v1) | 154 MB |
| + cohort export (synthetic-v1: 7,560 rows, 1.4 MB JSON) | 164 MB peak |
| synthetic-v2 export (21,600 rows, 1.9 MB JSON) | 161 MB peak |
| torch, shap, FastAPI/uvicorn, 3 PyTorch models, SHAP predictions | **not measured** |

So the service needs **more than ~165 MB** plus whatever PyTorch, SHAP (with numba) and uvicorn add.
That remainder is the dominant part and is unknown until measured.

The main app (Node) was measured under load — cohort import of synthetic-v2 (300 patients, 21,600
rows), scoring all patients, repeated dashboard/patient-list requests: **peak ~133 MB**. That measurement
used the test-only database driver, not `pg`. It leaves large headroom on 512 MB, but confirm it in
Render's metrics after deploying.

## How to determine the minimum practical size (required before choosing a plan)

1. Full in-process measurement (all stages must say OK):
   ```bash
   pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
   pip install -r requirements.txt
   python scripts/measure_memory.py --version synthetic-v1 --predictions 50 --json memory-v1.json
   ```
2. Decisive test — the real image under the plan's memory cap:
   ```bash
   docker build -t intellicare-ml .
   docker run --rm -m 512m --memory-swap 512m -e ML_API_KEY=test -p 10000:10000 intellicare-ml
   # in another terminal: GET /health (expect 200), then POST /predict once per model, then
   docker stats --no-stream            # note MEM USAGE
   ```
   If the container is killed (exit code 137) or `/health` never returns 200, 512 MB is not enough.

## Decision rule

| Measured peak (step 1) and step 2 result | Minimum practical plan |
|---|---|
| ≤ 384 MB (25 % headroom) **and** the 512 MB container passes | `free` for evaluation (expect slow responses on 0.1 CPU and ~1 min wake-up), `0.5c-512mb` to stay awake |
| > 384 MB, or the 512 MB container fails | **`1c-2g`** |

Until steps 1–2 are done, plan for **`1c-2g`** for the ML service. `render.yaml` still says `free` only
so that nothing is billed without your decision. It is marked UNVERIFIED there. CPU also matters: on
0.1 CPU, Random Forest TreeSHAP and the recurrent models will be noticeably slower than locally.

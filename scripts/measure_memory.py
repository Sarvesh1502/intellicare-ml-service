
"""Measure the ML service's memory footprint, stage by stage.

Usage:
    python scripts/measure_memory.py
    python scripts/measure_memory.py --version synthetic-v1 --predictions 50 --json out.json

Stages:
    interpreter -> scientific stack -> torch -> shap ->
    FastAPI app + models -> predictions with all five models ->
    cohort export.

Linux:
    Uses /proc/self/status and resource for RSS and peak RSS.

Windows:
    Uses Windows GetProcessMemoryInfo through ctypes.
    Measurements are for local debugging only.

IMPORTANT:
    Windows measurements cannot certify Render container memory requirements.
    The decisive deployment measurement must run inside the actual Linux
    Docker image under the intended container memory limit.
"""

import argparse
import json
import os
import sys
import time
import ctypes
from ctypes import wintypes
from pathlib import Path

if sys.platform != "win32":
    import resource


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------
# Windows memory measurement
# ---------------------------------------------------------------------

def windows_memory_counters():
    """Return the current and peak working set in bytes on Windows."""

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)

    # IMPORTANT:
    # Explicitly declare the return type. Windows HANDLE is pointer-sized.
    # Without this, ctypes can truncate the handle on 64-bit Windows.
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    process_handle = kernel32.GetCurrentProcess()

    if not process_handle:
        raise ctypes.WinError(ctypes.get_last_error())

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)

    success = psapi.GetProcessMemoryInfo(
        process_handle,
        ctypes.byref(counters),
        counters.cb,
    )

    if not success:
        raise ctypes.WinError(ctypes.get_last_error())

    return (
        counters.WorkingSetSize,
        counters.PeakWorkingSetSize,
    )


# ---------------------------------------------------------------------
# Memory measurement functions
# ---------------------------------------------------------------------

def rss_mb():
    """Return current resident memory in MB."""

    if sys.platform == "win32":
        current_bytes, _ = windows_memory_counters()
        return current_bytes / (1024 * 1024)

    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024

    return float("nan")


def peak_mb():
    """Return peak resident memory in MB."""

    if sys.platform == "win32":
        _, peak_bytes = windows_memory_counters()
        return peak_bytes / (1024 * 1024)

    # Linux resource reports ru_maxrss in KiB.
    return (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    )


# ---------------------------------------------------------------------
# Stage execution
# ---------------------------------------------------------------------

stages = []


def stage(name, fn):
    start_time = time.time()

    try:
        detail = fn()
        status = "OK"

    except ImportError as e:
        detail = f"missing package: {e.name}"
        status = "SKIPPED"

    except Exception as e:
        detail = f"{type(e).__name__}: {e}"
        status = "FAILED"

    current_rss = rss_mb()
    current_peak = peak_mb()

    result = {
        "stage": name,
        "status": status,
        "rss_mb": round(current_rss, 1),
        "peak_mb": round(current_peak, 1),
        "seconds": round(time.time() - start_time, 2),
        "detail": detail,
    }

    stages.append(result)

    print(
        f"{name:<38} "
        f"{status:<8} "
        f"rss={result['rss_mb']:>7.1f} MB  "
        f"peak={result['peak_mb']:>7.1f} MB  "
        f"{detail or ''}"
    )


# ---------------------------------------------------------------------
# Main measurement workflow
# ---------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        default=os.getenv(
            "INTELLICARE_MODEL_VERSION",
            "synthetic-v1",
        ),
    )

    parser.add_argument(
        "--predictions",
        type=int,
        default=20,
    )

    parser.add_argument("--json")

    args = parser.parse_args()

    if args.predictions < 1:
        parser.error("--predictions must be at least 1")

    os.environ["INTELLICARE_MODEL_VERSION"] = args.version

    state = {}

    # Stage 1: Interpreter
    stage("interpreter", lambda: None)

    # Stage 2: Scientific stack
    def scientific_stack():
        import numpy
        import pandas
        import sklearn
        import joblib

        return f"sklearn {sklearn.__version__}"

    stage(
        "numpy/pandas/scikit-learn",
        scientific_stack,
    )

    # Stage 3: PyTorch
    def torch_import():
        import torch

        return (
            f"torch {torch.__version__} "
            f"cuda={torch.version.cuda}"
        )

    stage("import torch", torch_import)

    # Stage 4: SHAP
    def shap_import():
        import shap

        return f"shap {shap.__version__}"

    stage("import shap", shap_import)

    # Stage 5: FastAPI application and model loading
    def app_import():
        from app import main as app_main

        state["reg"] = app_main.registry()

        return (
            f"loaded {sorted(state['reg'].engines)}; "
            f"errors {sorted(state['reg'].errors)}"
        )

    stage(
        "FastAPI app + models loaded",
        app_import,
    )

    # Stage 6: Model registry fallback
    def registry_only():
        if "reg" in state:
            return "already loaded by app import"

        from app import settings
        from app.inference.engine import ModelRegistry

        state["reg"] = ModelRegistry(
            settings.ARTIFACT_ROOT,
            args.version,
        )

        return (
            f"loaded {sorted(state['reg'].engines)}; "
            f"errors {sorted(state['reg'].errors)}"
        )

    stage(
        "model registry (without FastAPI)",
        registry_only,
    )

    # Stage 7: Predictions using all five models
    def predict():
        from app.data.generator import FEATURES, generate

        df, _, _ = generate(args.version)

        reg = state["reg"]
        ran = {}

        for model_name, engine in reg.engines.items():

            count = 0

            for patient_id in df.patient_id.unique()[
                :args.predictions
            ]:

                patient_data = df[
                    df.patient_id == patient_id
                ].head(24)

                series = [
                    {
                        "timestamp": str(timestamp),
                        "values": {
                            feature: (
                                None if value != value
                                else float(value)
                            )
                            for feature, value in zip(
                                FEATURES,
                                row,
                            )
                        },
                    }
                    for timestamp, row in zip(
                        patient_data.timestamp,
                        patient_data[FEATURES].to_numpy(),
                    )
                ]

                engine.predict(series)
                count += 1

            ran[model_name] = count

        expected_models = {
            "logistic_regression",
            "random_forest",
            "lstm",
            "gru",
            "lstm_attention",
        }

        missing = sorted(
            expected_models - set(ran)
        )

        if missing:
            raise RuntimeError(
                "Models not loaded: " + ", ".join(missing)
            )

        return f"predictions per model: {ran}"

    stage(
        "predictions, all five models",
        predict,
    )

    # Stage 8: Cohort export
    def cohort_export():
        from app.data.generator import generate

        observations, patients, metadata = generate(
            args.version
        )

        rows = (
            observations
            .astype(object)
            .where(observations.notna(), None)
            .values
            .tolist()
        )

        payload = json.dumps(
            {
                "rows": rows,
                "patients": (
                    patients
                    .astype(object)
                    .where(patients.notna(), None)
                    .to_dict("records")
                ),
            },
            default=str,
        )

        return (
            f"{args.version}: "
            f"{len(rows)} rows, "
            f"{len(payload) / 1e6:.1f} MB JSON"
        )

    stage(
        "cohort export (largest response)",
        cohort_export,
    )

    # -----------------------------------------------------------------
    # Final report
    # -----------------------------------------------------------------

    complete = all(
        item["status"] == "OK"
        for item in stages
        if item["stage"] != "model registry (without FastAPI)"
    )

    final_peak = round(peak_mb(), 1)

    result = {
        "version": args.version,
        "complete": complete,
        "peak_mb": final_peak,
        "stages": stages,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "measurement_scope": (
            "Windows local process measurement; "
            "not a Linux container memory certification."
            if sys.platform == "win32"
            else "Linux process measurement."
        ),
    }

    print(
        f"\nPEAK RSS: {final_peak} MB  -> measurement "
        f"{'COMPLETE' if complete else 'INCOMPLETE (do not size the instance from this)'}"
    )

    if complete:

        if sys.platform == "win32":
            print(
                "Windows measurement only. "
                "Run the actual Docker image under a memory cap "
                "to determine Render sizing."
            )

        elif final_peak <= 384:
            print(
                "Fits a 512 MB plan with 25% headroom"
            )

        else:
            print(
                "Needs more than 512 MB: "
                "use the 1 CPU / 2 GB plan (1c-2g) or larger"
            )

    if args.json:
        output_path = Path(args.json)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )

        print(f"JSON report saved: {output_path}")


if __name__ == "__main__":
    main()

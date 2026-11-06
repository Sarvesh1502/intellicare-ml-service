"""Training entry point.

Training is intentionally blocked until an authorized research dataset is supplied.
No model artifact or performance number is created by default.
"""
import argparse, yaml
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    raise RuntimeError(
        "Model training pending authorized dataset integration. "
        "Connect an approved research dataset, run patient-level splitting, "
        "fit preprocessing on training patients only, then train/evaluate."
    )

if __name__ == "__main__":
    main()

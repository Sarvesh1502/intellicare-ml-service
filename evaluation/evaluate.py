"""Evaluation entry point for completed experiments."""
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", required=True)
    args = parser.parse_args()
    print("Evaluation requires a genuinely trained artifact and held-out patient-level test set.")
    print("Artifact:", args.artifact)

if __name__ == "__main__":
    main()

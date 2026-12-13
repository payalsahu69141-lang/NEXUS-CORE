"""Command-line entry point for Experiment 001."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from .experiment import run_experiment_001


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NEXUS-CORE Experiment 001")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    report = run_experiment_001(epochs=args.epochs, seed=args.seed, device=args.device)
    print(json.dumps(asdict(report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

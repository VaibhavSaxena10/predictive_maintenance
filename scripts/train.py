"""Train and benchmark the LSTM, GRU and Transformer models.

Examples:
    python scripts/train.py
    python scripts/train.py --datasets FD001 --epochs 1 --max-engines 5 --output-dir tmp/smoke
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from optimendix.config import Config, load_config
from optimendix.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and benchmark OptiMendix RUL models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a YAML config (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--datasets", nargs="+", default=None, help="Subset of datasets to run, e.g. FD001 FD003."
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument(
        "--max-engines",
        type=int,
        default=None,
        help="Use only engines 1..N of each dataset (quick smoke runs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write models and results under this folder instead of the configured "
        "saved_models/ and results/.",
    )
    return parser.parse_args()


def apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    """Return a copy of ``cfg`` with the command-line overrides applied."""
    if args.datasets:
        cfg = replace(cfg, data=replace(cfg.data, datasets=args.datasets))
    if args.epochs is not None:
        cfg = replace(cfg, training=replace(cfg.training, epochs=args.epochs))
    if args.output_dir is not None:
        out = args.output_dir.resolve()
        cfg = replace(
            cfg,
            paths=replace(cfg.paths, model_dir=out / "saved_models", results_dir=out / "results"),
        )
    return cfg


def main() -> None:
    setup_logging()
    # Import after logging setup so TensorFlow picks up TF_CPP_MIN_LOG_LEVEL.
    from optimendix.training import run_benchmark

    args = parse_args()
    run_benchmark(apply_overrides(load_config(args.config), args), max_engines=args.max_engines)


if __name__ == "__main__":
    main()

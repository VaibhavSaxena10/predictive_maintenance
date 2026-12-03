import argparse
from dataclasses import replace
from pathlib import Path

from optimendix.config import load_config
from optimendix.training import run_benchmark


def parse_args():
    parser = argparse.ArgumentParser(description="Train and benchmark OptiMendix RUL models.")
    parser.add_argument("--config", type=Path, default=None,
                        help="Path to a YAML config (default: configs/config.yaml).")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Subset of datasets to run, e.g. FD001 FD003.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--max-engines", type=int, default=None,
                        help="Use only engines 1..N of each dataset (quick smoke runs).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Write models and results under this folder instead of the "
                             "configured saved_models/ and results/.")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.datasets:
        cfg = replace(cfg, data=replace(cfg.data, datasets=args.datasets))
    if args.epochs is not None:
        cfg = replace(cfg, training=replace(cfg.training, epochs=args.epochs))
    if args.output_dir is not None:
        out = args.output_dir.resolve()
        cfg = replace(cfg, paths=replace(cfg.paths, model_dir=out / "saved_models",
                                         results_dir=out / "results"))
    run_benchmark(cfg, max_engines=args.max_engines)


if __name__ == "__main__":
    main()

"""Train (or reload) every model on every dataset and benchmark them."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import Callback, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Model, load_model

from optimendix.callbacks import EpochMetricsLogger
from optimendix.config import Config, load_config
from optimendix.data import load_train_data
from optimendix.metrics import regression_metrics
from optimendix.models import MODEL_REGISTRY, build_model
from optimendix.plotting import (
    plot_metric_summary,
    plot_model_rul_comparison,
    plot_rul_predictions,
    plot_training_curves,
)
from optimendix.preprocessing import build_sequences

logger = logging.getLogger(__name__)

RESULT_COLUMNS = ["Dataset", "Model", "MAE", "RMSE", "R2"]


def _metrics_csv(result_dir: Path, label: str, dataset: str) -> Path:
    return result_dir / f"{label}_live_metrics_{dataset}.csv"


def prepare_dataset(
    cfg: Config, dataset: str, max_engines: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Load, window and split one dataset. Returns ``None`` if its file is missing."""
    file_path = cfg.paths.data_dir / f"train_{dataset}.txt"
    if not file_path.exists():
        logger.warning("%s not found. Skipping.", file_path)
        return None

    df = load_train_data(file_path, max_rul=cfg.data.max_rul)
    if max_engines is not None:
        df = df[df["engine_id"] <= max_engines]

    X, y, _ = build_sequences(df, dataset, cfg.data, random_state=cfg.training.random_state)
    return train_test_split(
        X, y, test_size=cfg.training.val_size, random_state=cfg.training.random_state
    )


def load_or_build_models(
    cfg: Config, dataset: str, input_shape: tuple[int, int], model_dir: Path, result_dir: Path
) -> tuple[dict[str, Model], set[str]]:
    """Load each saved model, or build a new one when no file exists.

    Returns the models keyed by registry key, and the keys that still need training.
    For loaded models the training curve is redrawn from the saved per-epoch CSV.
    """
    models, to_train = {}, set()
    for key, spec in MODEL_REGISTRY.items():
        path = model_dir / spec.filename
        if path.exists():
            logger.info("Loading %s model for %s", spec.label, dataset)
            model = load_model(path, compile=False)
            model.compile(optimizer="adam", loss="mse", metrics=["mae"])
            csv_file = _metrics_csv(result_dir, spec.label, dataset)
            if csv_file.exists():
                plot_training_curves(pd.read_csv(csv_file), spec.label, dataset, result_dir)
        else:
            logger.info("Building new %s model for %s", spec.label, dataset)
            model = build_model(key, input_shape, cfg.model)
            to_train.add(key)
        models[key] = model
    return models, to_train


def train_model(
    cfg: Config,
    key: str,
    model: Model,
    splits: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    dataset: str,
    model_dir: Path,
    result_dir: Path,
    lr_scheduler: Callback,
) -> None:
    """Fit one model with early stopping, save it and plot its training curves."""
    X_train, X_val, y_train, y_val = splits
    spec = MODEL_REGISTRY[key]
    logger.info("Training %s on %s ...", spec.label, dataset)
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=cfg.training.early_stopping_patience,
        restore_best_weights=True,
    )
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=cfg.training.epochs,
        batch_size=cfg.training.batch_size,
        callbacks=[
            early_stopping,
            EpochMetricsLogger(_metrics_csv(result_dir, spec.label, dataset)),
            lr_scheduler,
        ],
        verbose=0,
    )
    path = model_dir / spec.filename
    model.save(path)
    logger.info("Saved %s model to %s", spec.label, path)
    plot_training_curves(history.history, spec.label, dataset, result_dir)


def evaluate_models(
    models: dict[str, Model], X_val: np.ndarray, y_val: np.ndarray, dataset: str, batch_size: int
) -> tuple[list[list], dict[str, np.ndarray]]:
    """Score every model on the validation split. Returns result rows and predictions."""
    rows, preds = [], {}
    for key, model in models.items():
        label = MODEL_REGISTRY[key].label
        logger.info("Evaluating %s on %s ...", label, dataset)
        y_pred = model.predict(X_val, batch_size=batch_size)
        preds[label] = y_pred.flatten()
        scores = regression_metrics(y_val, y_pred)
        rows.append([dataset, label, scores["MAE"], scores["RMSE"], scores["R2"]])
        logger.info(
            "%s results -> MAE: %.3f | RMSE: %.3f | R2: %.3f",
            label,
            scores["MAE"],
            scores["RMSE"],
            scores["R2"],
        )
    return rows, preds


def run_benchmark(cfg: Config | None = None, max_engines: int | None = None) -> pd.DataFrame:
    """Train missing models, evaluate all of them and write results and plots.

    Models that already exist under ``cfg.paths.model_dir`` are loaded, not
    retrained. Writes ``all_datasets_comparison.csv`` and summary plots to
    ``cfg.paths.results_dir`` and returns the results table.
    """
    cfg = cfg or load_config()
    model_root, results_root = Path(cfg.paths.model_dir), Path(cfg.paths.results_dir)
    model_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    all_rows: list[list] = []
    preds_by_dataset: dict[str, dict[str, np.ndarray]] = {}
    # One scheduler instance is shared across models; Keras resets it at the start of each fit.
    lr_scheduler = ReduceLROnPlateau(
        monitor="val_loss",
        factor=cfg.training.lr_reduce_factor,
        patience=cfg.training.lr_reduce_patience,
        verbose=1,
    )

    for dataset in cfg.data.datasets:
        logger.info("Processing dataset %s", dataset)
        splits = prepare_dataset(cfg, dataset, max_engines)
        if splits is None:
            continue
        X_train, X_val, y_train, y_val = splits

        model_dir, result_dir = model_root / dataset, results_root / dataset
        model_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)

        models, to_train = load_or_build_models(
            cfg, dataset, X_train.shape[1:], model_dir, result_dir
        )
        for key in models:
            if key in to_train:
                train_model(
                    cfg, key, models[key], splits, dataset, model_dir, result_dir, lr_scheduler
                )

        rows, preds = evaluate_models(models, X_val, y_val, dataset, cfg.training.batch_size)
        all_rows += rows
        preds_by_dataset[dataset] = preds
        plot_rul_predictions(y_val, preds, result_dir / f"rul_comparison_{dataset}.png")

    results = pd.DataFrame(all_rows, columns=RESULT_COLUMNS)
    csv_out = results_root / "all_datasets_comparison.csv"
    results.to_csv(csv_out, index=False)
    logger.info("Consolidated results saved -> %s", csv_out)

    plot_metric_summary(results, results_root / "summary_mae_rmse_comparison.png")
    plot_model_rul_comparison(preds_by_dataset, results_root / "model_rul_comparison.png")
    return results

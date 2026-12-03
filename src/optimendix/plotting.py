"""Matplotlib figures for training curves and model comparisons."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODEL_COLORS = ["#a50b0b", "#ffd900", "#190aea"]  # red, yellow, blue


def plot_rul_predictions(
    y_true: np.ndarray,
    preds: Mapping[str, np.ndarray],
    out_path: str | Path,
    max_points: int = 200,
) -> None:
    """Overlay actual RUL and each model's predictions for the first ``max_points`` samples."""
    plt.figure(figsize=(10, 5))
    n = min(len(y_true), max_points)
    plt.plot(y_true[:n], label="Actual RUL", linewidth=2)
    for name, pred in preds.items():
        plt.plot(pred[:n], label=f"{name} Predicted")
    plt.xlabel("Sample")
    plt.ylabel("RUL")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    logger.info("Saved RUL comparison plot -> %s", out_path)


def plot_training_curves(
    metrics: Mapping | pd.DataFrame, model_name: str, dataset: str, out_dir: str | Path
) -> Path:
    """Plot train/validation loss and MAE side by side.

    ``metrics`` is anything indexable by ``loss``, ``val_loss``, ``mae`` and
    ``val_mae``: a Keras ``History.history`` dict or the per-epoch CSV as a
    DataFrame.
    """
    plt.figure(figsize=(10, 4))
    for idx, (key, label, ylabel) in enumerate([("loss", "Loss", "MSE"), ("mae", "MAE", "MAE")], 1):
        plt.subplot(1, 2, idx)
        plt.plot(metrics[key], label=f"Train {label}")
        plt.plot(metrics[f"val_{key}"], label=f"Val {label}")
        plt.title(f"{model_name} {label} ({dataset})")
        plt.xlabel("Epochs")
        plt.ylabel(ylabel)
        plt.legend()
    plt.tight_layout()
    out_path = Path(out_dir) / f"{model_name}_accuracy_curve_{dataset}.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    logger.info("Saved training curve for %s -> %s", model_name, out_path)
    return out_path


def plot_model_rul_comparison(
    preds_by_dataset: Mapping[str, Mapping[str, np.ndarray]],
    out_path: str | Path,
    model_names: tuple[str, ...] = ("LSTM", "GRU", "TRF"),
) -> None:
    """Bar chart of the mean predicted RUL per model and dataset (0 if a model is missing)."""
    datasets = sorted(preds_by_dataset)
    means = {
        model: [
            np.mean(preds_by_dataset[ds][model]) if model in preds_by_dataset[ds] else 0
            for ds in datasets
        ]
        for model in model_names
    }

    x = np.arange(len(datasets))
    width = 0.25
    plt.figure(figsize=(12, 6))
    for i, model in enumerate(model_names):
        plt.bar(x + i * width, means[model], width, label=model, color=MODEL_COLORS[i])

    plt.xlabel("Dataset", fontsize=12, fontweight="bold")
    plt.ylabel("Average Predicted RUL", fontsize=12, fontweight="bold")
    plt.title("Model RUL Comparison Across Datasets", fontsize=14, fontweight="bold")
    plt.xticks(x + width, datasets, fontsize=11)
    plt.legend(fontsize=11)
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved model RUL comparison -> %s", out_path)


def plot_metric_summary(results: pd.DataFrame, out_path: str | Path) -> None:
    """Grouped bar charts of MAE, RMSE and R² per dataset and model."""
    datasets = results["Dataset"].unique()
    models = results["Model"].unique()
    width = 0.2
    x = np.arange(len(datasets))

    plt.figure(figsize=(18, 5))
    for idx, (metric, label) in enumerate([("MAE", "MAE"), ("RMSE", "RMSE"), ("R2", "R²")], 1):
        plt.subplot(1, 3, idx)
        for i, model in enumerate(models):
            vals = results[results["Model"] == model][metric]
            plt.bar(
                x + i * width,
                vals,
                width=width,
                label=model,
                color=MODEL_COLORS[i % len(MODEL_COLORS)],
            )
        plt.xticks(x + width * (len(models) - 1) / 2, datasets)
        plt.xlabel("Dataset")
        plt.ylabel(label)
        plt.title(f"{label} Comparison")
        if idx == 1:
            plt.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    logger.info("Saved metric summary plot -> %s", out_path)

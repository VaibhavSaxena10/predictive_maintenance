"""Regression metrics and RUL health labels."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return MAE, RMSE and R² for a set of RUL predictions."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def health_status(rul: float, healthy_above: float = 80, moderate_above: float = 40) -> str:
    """Map a predicted RUL to a Healthy / Moderate / Critical label."""
    if rul > healthy_above:
        return "Healthy ✅"
    if rul > moderate_above:
        return "Moderate ⚠️"
    return "Critical 🔴"

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def get_health_status(rul_value, healthy_above=80, moderate_above=40):
    if rul_value > healthy_above:
        return "Healthy ✅"
    elif rul_value > moderate_above:
        return "Moderate ⚠️"
    else:
        return "Critical 🔴"

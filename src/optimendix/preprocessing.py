"""Turn C-MAPSS dataframes into scaled, windowed model inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

from optimendix.config import DataConfig

OP_SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]


def smooth_sensors(df: pd.DataFrame, sensor_cols: list[str], window: int) -> pd.DataFrame:
    """Apply a trailing moving average to each sensor, per engine."""
    for col in sensor_cols:
        df[col] = df.groupby("engine_id")[col].transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
    return df


def add_regime_labels(df: pd.DataFrame, n_clusters: int, random_state: int) -> pd.DataFrame:
    """Cluster the operating settings with KMeans and store the label in a ``regime`` column."""
    km = KMeans(n_clusters=n_clusters, random_state=random_state)
    df["regime"] = km.fit_predict(df[OP_SETTING_COLS].values)
    return df


def scale_global(df: pd.DataFrame, sensor_cols: list[str]) -> tuple[pd.DataFrame, MinMaxScaler]:
    """Min-max scale the sensors with a single scaler fit on the whole frame."""
    scaler = MinMaxScaler()
    df[sensor_cols] = scaler.fit_transform(df[sensor_cols])
    return df, scaler


def scale_per_regime(
    df: pd.DataFrame, sensor_cols: list[str]
) -> tuple[pd.DataFrame, dict[int, MinMaxScaler]]:
    """Min-max scale the sensors separately within each operating regime."""
    # float columns so scaled values can be assigned back into integer sensors
    df[sensor_cols] = df[sensor_cols].astype("float64")

    scalers = {}
    for regime in df["regime"].unique():
        mask = df["regime"] == regime
        scaler = MinMaxScaler()
        df.loc[mask, sensor_cols] = scaler.fit_transform(df.loc[mask, sensor_cols])
        scalers[regime] = scaler
    return df, scalers


def make_windows(
    df: pd.DataFrame, sensor_cols: list[str], seq_length: int, step: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Slide a window of ``seq_length`` cycles over each engine.

    Returns ``X`` with shape ``(n_windows, seq_length, n_sensors)`` and ``y``
    holding the RUL at the last cycle of each window.
    """
    X, y = [], []
    for engine_id in df["engine_id"].unique():
        engine = df[df["engine_id"] == engine_id].sort_values("cycle")
        sensors = engine[sensor_cols].values
        rul = engine["RUL"].values
        for start in range(0, len(engine) - seq_length + 1, step):
            X.append(sensors[start : start + seq_length])
            y.append(rul[start + seq_length - 1])
    return np.array(X, dtype="float32"), np.array(y, dtype="float32")


def build_sequences(
    df: pd.DataFrame, dataset: str, cfg: DataConfig, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, MinMaxScaler | dict[int, MinMaxScaler]]:
    """Full preprocessing pipeline for one dataset.

    Multi-regime datasets (FD002/FD004 by default) are clustered into
    operating regimes and scaled per regime; the others use one global scaler.
    Returns ``(X, y, scalers)``. The input frame is not modified.
    """
    sensor_cols = cfg.sensor_cols
    df = df.copy()

    per_regime = cfg.regime_scaling and dataset in cfg.multi_regime_datasets
    if per_regime:
        df = add_regime_labels(df, n_clusters=cfg.n_regimes, random_state=random_state)

    if cfg.smoothing:
        df = smooth_sensors(df, sensor_cols, window=cfg.smoothing_window)

    if per_regime:
        df, scalers = scale_per_regime(df, sensor_cols)
    else:
        df, scalers = scale_global(df, sensor_cols)

    X, y = make_windows(df, sensor_cols, seq_length=cfg.seq_length, step=cfg.window_step)
    return X, y, scalers

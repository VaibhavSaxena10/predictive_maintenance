"""Loading NASA C-MAPSS turbofan files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from optimendix.config import DataConfig

N_RAW_SENSORS = 21
COLUMNS = (
    ["engine_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, N_RAW_SENSORS + 1)]
)


def load_train_data(file_path: str | Path, max_rul: int | None = 125) -> pd.DataFrame:
    """Load a C-MAPSS training file and add the RUL target.

    RUL is the number of cycles until the engine's last recorded cycle,
    clipped at ``max_rul`` (piecewise-linear target). Pass ``None`` to disable
    clipping.
    """
    df = pd.read_csv(file_path, sep=" ", header=None)
    df = df.dropna(axis=1, how="all")  # trailing spaces produce empty columns
    df.columns = COLUMNS

    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    if max_rul is not None:
        df["RUL"] = df["RUL"].clip(upper=max_rul)
    return df


def load_test_window(dataset: str, data_dir: str | Path, cfg: DataConfig) -> np.ndarray:
    """Return the first ``cfg.seq_length`` rows of ``test_<dataset>.txt`` as one model input.

    Values are the raw (unscaled) readings of the configured sensors, shaped
    ``(1, seq_length, n_features)``.
    """
    if dataset not in cfg.datasets:
        raise ValueError(f"Dataset file for {dataset} not found.")
    file_path = Path(data_dir) / f"test_{dataset}.txt"

    rows = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            vals = line.split()
            if len(vals) < len(COLUMNS):
                continue
            # sensor_i (1-based) sits at column index 4 + i
            rows.append([float(vals[4 + s]) for s in cfg.sensors])

    if len(rows) < cfg.seq_length:
        raise ValueError(f"Test file {file_path} has fewer than {cfg.seq_length} timesteps.")

    window = np.array(rows[: cfg.seq_length], dtype=np.float32)
    return window.reshape(1, cfg.seq_length, cfg.n_features)

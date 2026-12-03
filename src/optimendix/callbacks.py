"""Keras training callbacks."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from tensorflow.keras.callbacks import Callback

logger = logging.getLogger(__name__)


class EpochMetricsLogger(Callback):
    """Log loss/MAE after every epoch and rewrite them to a CSV file."""

    def __init__(self, out_file: str | Path):
        super().__init__()
        self.out_file = out_file
        self.rows: list[dict] = []

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        logs = logs or {}
        row = {
            "epoch": epoch + 1,
            "loss": logs.get("loss"),
            "val_loss": logs.get("val_loss"),
            "mae": logs.get("mae"),
            "val_mae": logs.get("val_mae"),
        }
        self.rows.append(row)
        logger.info(
            "Epoch %02d | loss %.4f | val_loss %.4f | mae %.4f | val_mae %.4f",
            row["epoch"],
            row["loss"],
            row["val_loss"],
            row["mae"],
            row["val_mae"],
        )
        pd.DataFrame(self.rows).to_csv(self.out_file, index=False)

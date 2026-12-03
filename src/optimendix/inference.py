"""Model discovery, loading and input parsing for prediction."""

from __future__ import annotations

from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd
from PyPDF2 import PdfReader
from tensorflow.keras.models import Model, load_model


def discover_models(model_dir: str | Path) -> dict[str, Path]:
    """Find ``<model_dir>/<dataset>/<name>.keras`` files, keyed as ``<dataset>_<name>``."""
    model_dir = Path(model_dir)
    return {
        f"{path.parent.name}_{path.stem}": path
        for path in sorted(model_dir.glob("*/*.keras"))
    }


def load_inference_model(path: str | Path) -> Model:
    """Load a saved model for prediction only (no optimizer state)."""
    return load_model(path, compile=False)


def _to_window(values, seq_length: int, n_features: int) -> np.ndarray:
    """Take the first ``seq_length * n_features`` values and shape them as one model input."""
    required = seq_length * n_features
    return np.array(values[:required], dtype=np.float32).reshape(1, seq_length, n_features)


def random_input(seq_length: int, n_features: int) -> np.ndarray:
    """Uniform random input in [0, 1), shaped ``(1, seq_length, n_features)``."""
    return np.random.rand(1, seq_length, n_features).astype(np.float32)


def parse_pdf_input(pdf_file: IO[bytes], seq_length: int, n_features: int) -> np.ndarray:
    """Collect every number in the PDF's text and use the first ``seq_length * n_features``."""
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"  # image-only pages have no text

    numbers = []
    for token in text.split():
        try:
            numbers.append(float(token))
        except ValueError:
            continue

    required = seq_length * n_features
    if len(numbers) < required:
        raise ValueError(
            f"Not enough numeric data found in the PDF (expected at least {required} values, "
            f"found {len(numbers)})."
        )
    return _to_window(numbers, seq_length, n_features)


def parse_csv_input(csv_file: IO[bytes], seq_length: int, n_features: int) -> np.ndarray:
    """Read model input from a header-less CSV.

    Accepts either a table with at least ``seq_length`` rows and ``n_features``
    columns (top-left block is used) or any layout with at least
    ``seq_length * n_features`` values (read row by row).
    """
    df = pd.read_csv(csv_file, header=None)

    if df.shape[0] >= seq_length and df.shape[1] >= n_features:
        block = df.iloc[:seq_length, :n_features]
        return block.to_numpy(dtype=np.float32).reshape(1, seq_length, n_features)

    values = df.values.flatten()
    required = seq_length * n_features
    if len(values) < required:
        raise ValueError(f"Not enough data in CSV (expected at least {required} values).")
    return _to_window(values, seq_length, n_features)

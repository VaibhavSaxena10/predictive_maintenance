import os
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import (
    MultiHeadAttention, LayerNormalization, Dense, Dropout,
    Conv1D, GlobalAveragePooling1D
)
from PyPDF2 import PdfReader


def get_all_models(base_dir):
    model_paths = {}
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith(".keras"):
                rel_path = os.path.relpath(os.path.join(root, file), base_dir)
                parts = rel_path.split(os.sep)
                if len(parts) >= 2:
                    dataset, model_name = parts[0], parts[1].replace(".keras", "")
                    model_paths[f"{dataset}_{model_name}"] = os.path.join(root, file)
    return model_paths


CUSTOM_OBJECTS = {
    "MultiHeadAttention": MultiHeadAttention,
    "LayerNormalization": LayerNormalization,
    "Conv1D": Conv1D,
    "GlobalAveragePooling1D": GlobalAveragePooling1D,
    "Dense": Dense,
    "Dropout": Dropout,
}


def load_inference_model(path):
    return load_model(path, compile=False, custom_objects=CUSTOM_OBJECTS)


def _to_window(values, seq_length, n_features):
    """Take the first seq_length * n_features values and shape them as one model input."""
    required = seq_length * n_features
    return np.array(values[:required], dtype=np.float32).reshape(1, seq_length, n_features)


def random_input(seq_length, n_features):
    return np.random.rand(1, seq_length, n_features).astype(np.float32)


def extract_pdf_data(pdf_file, seq_length, n_features):
    """Extract numeric sensor data from PDF."""
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    numbers = []
    for token in text.replace("\n", " ").split():
        try:
            numbers.append(float(token))
        except ValueError:
            continue
    if len(numbers) < seq_length * n_features:
        raise ValueError("Not enough numeric data found in the PDF (expected 210 values).")
    return _to_window(numbers, seq_length, n_features)


def extract_csv_data(csv_file, seq_length, n_features):
    """Extract numeric sensor data from uploaded CSV file."""
    df = pd.read_csv(csv_file, header=None)

    # Case 1: 2D table with >= seq_length rows and >= n_features columns
    if df.shape[0] >= seq_length and df.shape[1] >= n_features:
        sub = df.iloc[:seq_length, :n_features]
        return sub.to_numpy(dtype=np.float32).reshape(1, seq_length, n_features)

    # Case 2: flat vector
    values = df.values.flatten()
    required = seq_length * n_features
    if len(values) < required:
        raise ValueError(f"Not enough data in CSV (expected at least {required} values).")
    return _to_window(values, seq_length, n_features)

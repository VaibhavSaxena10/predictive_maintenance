import os
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import (
    MultiHeadAttention, LayerNormalization, Dense, Dropout,
    Conv1D, GlobalAveragePooling1D
)
from PyPDF2 import PdfReader

from optimendix.constants import SEQ_LENGTH, N_SENSORS


def get_all_models(base_dir="saved_models"):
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


def _to_window(values):
    """Take the first SEQ_LENGTH * N_SENSORS values and shape them as one model input."""
    required = SEQ_LENGTH * N_SENSORS
    return np.array(values[:required], dtype=np.float32).reshape(1, SEQ_LENGTH, N_SENSORS)


def random_input():
    return np.random.rand(1, SEQ_LENGTH, N_SENSORS).astype(np.float32)


def extract_pdf_data(pdf_file):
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
    if len(numbers) < SEQ_LENGTH * N_SENSORS:
        raise ValueError("Not enough numeric data found in the PDF (expected 210 values).")
    return _to_window(numbers)


def extract_csv_data(csv_file):
    """Extract numeric sensor data from uploaded CSV file."""
    df = pd.read_csv(csv_file, header=None)

    # Case 1: 2D table with >=30 rows, >=14 cols
    if df.shape[0] >= SEQ_LENGTH and df.shape[1] >= N_SENSORS:
        sub = df.iloc[:SEQ_LENGTH, :N_SENSORS]
        return sub.to_numpy(dtype=np.float32).reshape(1, SEQ_LENGTH, N_SENSORS)

    # Case 2: flat vector
    values = df.values.flatten()
    required = SEQ_LENGTH * N_SENSORS
    if len(values) < required:
        raise ValueError(f"Not enough data in CSV (expected at least {required} values).")
    return _to_window(values)

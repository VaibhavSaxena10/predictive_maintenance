import os
import numpy as np
import pandas as pd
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


def get_health_status(rul_value):
    if rul_value > 80:
        return "Healthy ✅"
    elif rul_value > 40:
        return "Moderate ⚠️"
    else:
        return "Critical 🔴"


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
    required = SEQ_LENGTH * N_SENSORS
    if len(numbers) < required:
        raise ValueError("Not enough numeric data found in the PDF (expected 210 values).")
    arr = np.array(numbers[:required], dtype=np.float32).reshape(1, SEQ_LENGTH, N_SENSORS)
    return arr


def extract_csv_data(csv_file):
    """Extract numeric sensor data from uploaded CSV file."""
    df = pd.read_csv(csv_file, header=None)

    # Case 1: 2D table with >=30 rows, >=14 cols
    if df.shape[0] >= SEQ_LENGTH and df.shape[1] >= N_SENSORS:
        sub = df.iloc[:SEQ_LENGTH, :N_SENSORS]
        arr = sub.to_numpy(dtype=np.float32).reshape(1, SEQ_LENGTH, N_SENSORS)
        return arr

    # Case 2: flat vector
    values = df.values.flatten()
    required = SEQ_LENGTH * N_SENSORS
    if len(values) < required:
        raise ValueError(f"Not enough data in CSV (expected at least {required} values).")
    arr = np.array(values[:required], dtype=np.float32).reshape(1, SEQ_LENGTH, N_SENSORS)
    return arr

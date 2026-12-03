import os
import numpy as np
import pandas as pd

from optimendix.constants import MAX_RUL, SEQ_LENGTH, N_SENSORS, IMPORTANT_SENSORS


### CHANGED: new loader with RUL capping
def load_cmapss_train_adv(file_path, max_rul=MAX_RUL):
    cols = ['engine_id', 'cycle', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + \
           [f'sensor_{i}' for i in range(1, 22)]
    df = pd.read_csv(file_path, sep=' ', header=None)
    df.dropna(axis=1, how='all', inplace=True)
    df.columns = cols

    max_cycle = df.groupby('engine_id')['cycle'].max().reset_index()
    max_cycle.columns = ['engine_id', 'max_cycle']
    df = df.merge(max_cycle, on='engine_id', how='left')
    df['RUL'] = df['max_cycle'] - df['cycle']

    if max_rul is not None:
        df['RUL'] = df['RUL'].clip(upper=max_rul)

    df.drop('max_cycle', axis=1, inplace=True)
    return df


def get_dataset_sample(dataset, model_name):
    # Parse dataset part from model_name (e.g. FD001)
    dataset_folder = os.path.join("data")
    # Find appropriate RUL file or test file names; here use test_FDxxx.txt as sample
    file_map = {
        "FD001": "test_FD001.txt",
        "FD002": "test_FD002.txt",
        "FD003": "test_FD003.txt",
        "FD004": "test_FD004.txt"
    }
    if dataset not in file_map:
        raise ValueError(f"Dataset file for {dataset} not found.")
    file_path = os.path.join(dataset_folder, file_map[dataset])
    # Load sensor data from file: Assuming space-separated text; parse accordingly
    data = []
    with open(file_path, "r") as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) < 26:
                continue
            # cols: engine_id, cycle, op1, op2, op3, sensor_1..sensor_21
            # sensor_i is at index 4+i (1-indexed sensors start at col index 5)
            sensors = [float(vals[4 + s]) for s in IMPORTANT_SENSORS]
            data.append(sensors)

    if len(data) < SEQ_LENGTH:
        raise ValueError(f"Test file {file_path} has fewer than {SEQ_LENGTH} timesteps.")

    sample_array = np.array(data[:SEQ_LENGTH], dtype=np.float32).reshape(1, SEQ_LENGTH, N_SENSORS)
    return sample_array

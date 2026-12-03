import os
import numpy as np
import pandas as pd


def load_cmapss_train_adv(file_path, max_rul=125):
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


def get_dataset_sample(dataset, data_dir, data_cfg):
    if dataset not in data_cfg.datasets:
        raise ValueError(f"Dataset file for {dataset} not found.")
    file_path = os.path.join(data_dir, f"test_{dataset}.txt")
    seq_length = data_cfg.seq_length

    # Load sensor data from file: Assuming space-separated text; parse accordingly
    data = []
    with open(file_path, "r") as f:
        for line in f:
            vals = line.strip().split()
            if len(vals) < 26:
                continue
            # cols: engine_id, cycle, op1, op2, op3, sensor_1..sensor_21
            # sensor_i is at index 4+i (1-indexed sensors start at col index 5)
            sensors = [float(vals[4 + s]) for s in data_cfg.sensors]
            data.append(sensors)

    if len(data) < seq_length:
        raise ValueError(f"Test file {file_path} has fewer than {seq_length} timesteps.")

    return np.array(data[:seq_length], dtype=np.float32).reshape(1, seq_length, data_cfg.n_features)

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

from optimendix.constants import (
    SEQ_LENGTH, WINDOW_STEP, USE_SMOOTHING, SMOOTHING_WINDOW, RANDOM_STATE,
    USE_REGIME_SCALING
)

ALL_SENSOR_COLS = [f'sensor_{i}' for i in range(1, 22)]
OP_SETTING_COLS = ['op_setting_1', 'op_setting_2', 'op_setting_3']
# Datasets with six operating conditions, which get per-regime scaling
MULTI_REGIME_DATASETS = ["FD002", "FD004"]


def smooth_sensors(df, sensor_cols, window=SMOOTHING_WINDOW):
    for col in sensor_cols:
        df[col] = df.groupby('engine_id')[col].transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
    return df


def add_regime_id_kmeans(df, n_clusters=6, random_state=RANDOM_STATE):
    ops = df[OP_SETTING_COLS].values
    km = KMeans(n_clusters=n_clusters, random_state=random_state)
    df['regime'] = km.fit_predict(ops)
    return df


def scale_global(df, sensor_cols):
    scaler = MinMaxScaler()
    df[sensor_cols] = scaler.fit_transform(df[sensor_cols])
    return df, scaler


def scale_per_regime(df, sensor_cols):
    # ensure sensor columns are float so scaled values can be assigned back
    df[sensor_cols] = df[sensor_cols].astype('float64')

    scalers = {}
    for r in df['regime'].unique():
        mask = df['regime'] == r
        scaler = MinMaxScaler()
        df.loc[mask, sensor_cols] = scaler.fit_transform(df.loc[mask, sensor_cols])
        scalers[r] = scaler
    return df, scalers


def make_windows(df, sensor_cols, seq_length=SEQ_LENGTH, step=WINDOW_STEP):
    X, y = [], []
    for uid in df['engine_id'].unique():
        sub = df[df['engine_id'] == uid].sort_values('cycle')
        sensors = sub[sensor_cols].values
        rul = sub['RUL'].values
        for i in range(0, len(sub) - seq_length + 1, step):
            X.append(sensors[i:i + seq_length])
            y.append(rul[i + seq_length - 1])

    return np.array(X, dtype='float32'), np.array(y, dtype='float32')


def build_sequences(df, dataset, sensor_cols=None, seq_length=SEQ_LENGTH, step=WINDOW_STEP,
                    use_regime_scaling=USE_REGIME_SCALING, n_regimes=6,
                    random_state=RANDOM_STATE):
    if sensor_cols is None:
        sensor_cols = ALL_SENSOR_COLS
    df = df.copy()

    per_regime = use_regime_scaling and dataset in MULTI_REGIME_DATASETS
    if per_regime:
        df = add_regime_id_kmeans(df, n_clusters=n_regimes, random_state=random_state)

    if USE_SMOOTHING:
        df = smooth_sensors(df, sensor_cols, window=SMOOTHING_WINDOW)

    if per_regime:
        df, scalers = scale_per_regime(df, sensor_cols)
    else:
        df, scalers = scale_global(df, sensor_cols)

    X, y = make_windows(df, sensor_cols, seq_length=seq_length, step=step)
    return X, y, scalers

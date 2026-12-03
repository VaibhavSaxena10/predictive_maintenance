import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

from optimendix.config import DataConfig

ALL_SENSOR_COLS = [f'sensor_{i}' for i in range(1, 22)]
OP_SETTING_COLS = ['op_setting_1', 'op_setting_2', 'op_setting_3']


def smooth_sensors(df, sensor_cols, window):
    for col in sensor_cols:
        df[col] = df.groupby('engine_id')[col].transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
    return df


def add_regime_id_kmeans(df, n_clusters, random_state):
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


def make_windows(df, sensor_cols, seq_length, step=1):
    X, y = [], []
    for uid in df['engine_id'].unique():
        sub = df[df['engine_id'] == uid].sort_values('cycle')
        sensors = sub[sensor_cols].values
        rul = sub['RUL'].values
        for i in range(0, len(sub) - seq_length + 1, step):
            X.append(sensors[i:i + seq_length])
            y.append(rul[i + seq_length - 1])

    return np.array(X, dtype='float32'), np.array(y, dtype='float32')


def build_sequences(df, dataset, cfg=DataConfig(), random_state=42):
    sensor_cols = cfg.sensor_cols
    df = df.copy()

    per_regime = cfg.regime_scaling and dataset in cfg.multi_regime_datasets
    if per_regime:
        df = add_regime_id_kmeans(df, n_clusters=cfg.n_regimes, random_state=random_state)

    if cfg.smoothing:
        df = smooth_sensors(df, sensor_cols, window=cfg.smoothing_window)

    if per_regime:
        df, scalers = scale_per_regime(df, sensor_cols)
    else:
        df, scalers = scale_global(df, sensor_cols)

    X, y = make_windows(df, sensor_cols, seq_length=cfg.seq_length, step=cfg.window_step)
    return X, y, scalers

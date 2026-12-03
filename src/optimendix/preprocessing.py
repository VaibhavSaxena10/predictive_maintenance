import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans   ### CHANGED: for regime detection

from optimendix.constants import (
    SEQ_LENGTH, WINDOW_STEP, USE_SMOOTHING, SMOOTHING_WINDOW, RANDOM_STATE
)


### CHANGED: optional smoothing
def smooth_sensors(df, sensor_cols, window=SMOOTHING_WINDOW):
    for col in sensor_cols:
        df[col] = df.groupby('engine_id')[col].transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
    return df


### CHANGED: KMeans regime detection
def add_regime_id_kmeans(df, n_clusters=6, random_state=RANDOM_STATE):
    ops = df[['op_setting_1', 'op_setting_2', 'op_setting_3']].values
    km = KMeans(n_clusters=n_clusters, random_state=random_state)
    df['regime'] = km.fit_predict(ops)
    return df


### CHANGED: basic sequences (single scaler) – for FD001 & FD003
def make_sequences_basic(df,
                         seq_length=SEQ_LENGTH,
                         step=WINDOW_STEP,
                         sensor_cols=None):
    if sensor_cols is None:
        sensor_cols = [f'sensor_{i}' for i in range(1, 22)]

    if USE_SMOOTHING:
        df = smooth_sensors(df, sensor_cols, window=SMOOTHING_WINDOW)

    scaler = MinMaxScaler()
    df[sensor_cols] = scaler.fit_transform(df[sensor_cols])

    X, y = [], []
    for uid in df['engine_id'].unique():
        sub = df[df['engine_id'] == uid].sort_values('cycle')
        sensors = sub[sensor_cols].values
        rul = sub['RUL'].values
        for i in range(0, len(sub) - seq_length + 1, step):
            X.append(sensors[i:i + seq_length])
            y.append(rul[i + seq_length - 1])

    return np.array(X, dtype='float32'), np.array(y, dtype='float32'), scaler


### CHANGED: regime-aware sequences – for FD002 & FD004
def make_sequences_regime(df,
                          seq_length=SEQ_LENGTH,
                          step=WINDOW_STEP,
                          sensor_cols=None):
    if sensor_cols is None:
        sensor_cols = [f'sensor_{i}' for i in range(1, 22)]

    if USE_SMOOTHING:
        df = smooth_sensors(df, sensor_cols, window=SMOOTHING_WINDOW)

    # ensure sensor columns are float so scaled values can be assigned back
    df[sensor_cols] = df[sensor_cols].astype('float64')

    scalers = {}
    for r in df['regime'].unique():
        mask = df['regime'] == r
        scaler = MinMaxScaler()
        df.loc[mask, sensor_cols] = scaler.fit_transform(df.loc[mask, sensor_cols])
        scalers[r] = scaler

    X, y = [], []
    for uid in df['engine_id'].unique():
        sub = df[df['engine_id'] == uid].sort_values('cycle')
        sensors = sub[sensor_cols].values
        rul = sub['RUL'].values
        for i in range(0, len(sub) - seq_length + 1, step):
            X.append(sensors[i:i + seq_length])
            y.append(rul[i + seq_length - 1])

    return np.array(X, dtype='float32'), np.array(y, dtype='float32'), scalers

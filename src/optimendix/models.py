import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Input, Dense, Dropout, LSTM, GRU,
                                     LayerNormalization, MultiHeadAttention,
                                     GlobalAveragePooling1D, BatchNormalization,
                                     Bidirectional)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2


def build_lstm(input_shape):
    model = Sequential([
        Bidirectional(LSTM(128, return_sequences=True,
                           activation='tanh', recurrent_activation='sigmoid',
                           kernel_regularizer=l2(0.01), recurrent_regularizer=l2(0.01)),
                     input_shape=input_shape),
        BatchNormalization(),
        Dropout(0.3),

        Bidirectional(LSTM(64, return_sequences=False,
                           activation='tanh', recurrent_activation='sigmoid',
                           kernel_regularizer=l2(0.01), recurrent_regularizer=l2(0.01))),
        BatchNormalization(),
        Dropout(0.3),

        Dense(1, activation='linear')
    ])

    optimizer = Adam(learning_rate=0.001, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    return model


def build_gru(input_shape):
    model = Sequential([
        Bidirectional(GRU(128, return_sequences=True,
                          activation='tanh', recurrent_activation='sigmoid',
                          kernel_regularizer=l2(0.01), recurrent_regularizer=l2(0.01),
                          reset_after=True),
                     input_shape=input_shape),
        BatchNormalization(),
        Dropout(0.3),

        Bidirectional(GRU(64, return_sequences=False,
                          activation='tanh', recurrent_activation='sigmoid',
                          kernel_regularizer=l2(0.01), recurrent_regularizer=l2(0.01),
                          reset_after=True)),
        BatchNormalization(),
        Dropout(0.3),

        Dense(1, activation='linear')
    ])

    optimizer = Adam(learning_rate=0.001, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    return model


def positional_encoding(seq_len, d_model):
    pos = np.arange(seq_len)[:, np.newaxis]
    i = np.arange(d_model)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    angle_rads = pos * angle_rates
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pe[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return tf.cast(pe[np.newaxis, :], dtype=tf.float32)


def build_transformer(input_shape, d_model=64, num_heads=4, ff_dim=256):
    seq_len, n_features = input_shape
    inputs = Input(shape=input_shape)

    x = Dense(d_model, kernel_regularizer=l2(0.01))(inputs)
    pe = positional_encoding(seq_len, d_model)
    x = x + pe

    attn1 = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads,
                               dropout=0.1)(x, x)
    x1 = LayerNormalization(epsilon=1e-6)(x + attn1)

    ff1 = Dense(ff_dim, activation='relu', kernel_regularizer=l2(0.01))(x1)
    ff1 = Dropout(0.2)(ff1)
    ff1 = Dense(d_model, kernel_regularizer=l2(0.01))(ff1)
    x2 = LayerNormalization(epsilon=1e-6)(x1 + ff1)

    attn2 = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads,
                               dropout=0.1)(x2, x2)
    x3 = LayerNormalization(epsilon=1e-6)(x2 + attn2)

    ff2 = Dense(ff_dim, activation='relu', kernel_regularizer=l2(0.01))(x3)
    ff2 = Dropout(0.2)(ff2)
    ff2 = Dense(d_model, kernel_regularizer=l2(0.01))(ff2)
    x4 = LayerNormalization(epsilon=1e-6)(x3 + ff2)

    x_out = GlobalAveragePooling1D()(x4)
    x_out = Dropout(0.3)(x_out)
    outputs = Dense(1, activation='linear')(x_out)

    model = Model(inputs, outputs)

    optimizer = Adam(learning_rate=0.001, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    return model

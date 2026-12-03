import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Input, Dense, Dropout, LSTM, GRU,
                                     LayerNormalization, MultiHeadAttention,
                                     GlobalAveragePooling1D, BatchNormalization,
                                     Bidirectional)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2


def _compile(model):
    optimizer = Adam(learning_rate=0.001, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    return model


def _build_bidirectional_rnn(cell, input_shape, **cell_kwargs):
    """Two stacked bidirectional recurrent layers (128 -> 64 units) and a linear head."""
    def rnn(units, return_sequences):
        return cell(units, return_sequences=return_sequences,
                    activation='tanh', recurrent_activation='sigmoid',
                    kernel_regularizer=l2(0.01), recurrent_regularizer=l2(0.01),
                    **cell_kwargs)

    model = Sequential([
        Bidirectional(rnn(128, return_sequences=True), input_shape=input_shape),
        BatchNormalization(),
        Dropout(0.3),

        Bidirectional(rnn(64, return_sequences=False)),
        BatchNormalization(),
        Dropout(0.3),

        Dense(1, activation='linear')
    ])
    return _compile(model)


def build_lstm(input_shape):
    return _build_bidirectional_rnn(LSTM, input_shape)


def build_gru(input_shape):
    return _build_bidirectional_rnn(GRU, input_shape, reset_after=True)


def positional_encoding(seq_len, d_model):
    pos = np.arange(seq_len)[:, np.newaxis]
    i = np.arange(d_model)[np.newaxis, :]
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    angle_rads = pos * angle_rates
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angle_rads[:, 0::2])
    pe[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return tf.cast(pe[np.newaxis, :], dtype=tf.float32)


def _encoder_block(x, d_model, num_heads, ff_dim):
    attn = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads,
                              dropout=0.1)(x, x)
    x = LayerNormalization(epsilon=1e-6)(x + attn)

    ff = Dense(ff_dim, activation='relu', kernel_regularizer=l2(0.01))(x)
    ff = Dropout(0.2)(ff)
    ff = Dense(d_model, kernel_regularizer=l2(0.01))(ff)
    return LayerNormalization(epsilon=1e-6)(x + ff)


def build_transformer(input_shape, d_model=64, num_heads=4, ff_dim=256):
    seq_len, n_features = input_shape
    inputs = Input(shape=input_shape)

    x = Dense(d_model, kernel_regularizer=l2(0.01))(inputs)
    x = x + positional_encoding(seq_len, d_model)

    for _ in range(2):
        x = _encoder_block(x, d_model, num_heads, ff_dim)

    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='linear')(x)

    return _compile(Model(inputs, outputs))


# Display name used in results files -> (builder, saved model file name)
MODEL_REGISTRY = {
    'LSTM': (build_lstm, 'lstm.keras'),
    'GRU': (build_gru, 'gru.keras'),
    'TRF': (build_transformer, 'transformer.keras'),
}

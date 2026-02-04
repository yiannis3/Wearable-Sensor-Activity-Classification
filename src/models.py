from tensorflow.keras.layers import (  # type: ignore
    GRU,
    LSTM,
    BatchNormalization,
    Conv1D,
    Dense,
    Dropout,
    Flatten,
    Input,
    MaxPooling1D,
)
from tensorflow.keras.models import Sequential  # type: ignore
from tensorflow.keras.optimizers import Adam  # type: ignore


def build_1d_cnn_model(
    input_shape: tuple, num_classes: int, dropout_rate: float
) -> Sequential:
    """
    Builds and compiles a 1D CNN model for multi-class classification.

    Args:
        input_shape (tuple): The shape of the input data (timesteps, features).
        num_classes (int): The number of output classes.

    Returns:
        model (Sequential): Compiled 1D CNN model.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv1D(filters=64, kernel_size=3, activation="relu"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(dropout_rate),
            Conv1D(filters=128, kernel_size=3, activation="relu"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(dropout_rate),
            Flatten(),
            Dense(128, activation="relu"),
            BatchNormalization(),
            Dropout(dropout_rate),
            Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def build_1d_lstm_model(
    input_shape: tuple, num_classes: int, dropout_rate: float
) -> Sequential:
    """
    Builds and compiles an LSTM model for multi-class classification.

    Args:
        input_shape (tuple): The shape of the input data (timesteps, features).
        num_classes (int): The number of output classes.

    Returns:
        model (Sequential): Compiled LSTM model.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            LSTM(64, return_sequences=True),
            BatchNormalization(),
            Dropout(dropout_rate),
            LSTM(64),
            BatchNormalization(),
            Dropout(dropout_rate),
            Dense(64, activation="relu"),
            BatchNormalization(),
            Dropout(dropout_rate),
            Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def build_1d_gru_model(
    input_shape: tuple, num_classes: int, dropout_rate: float
) -> Sequential:
    """
    Builds and compiles a GRU model for multi-class classification.

    Args:
        input_shape (tuple): The shape of the input data (timesteps, features).
        num_classes (int): The number of output classes.

    Returns:
        model (Sequential): Compiled GRU model.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            GRU(64, return_sequences=True),
            BatchNormalization(),
            Dropout(dropout_rate),
            GRU(64),
            BatchNormalization(),
            Dropout(dropout_rate),
            Dense(64, activation="relu"),
            BatchNormalization(),
            Dropout(dropout_rate),
            Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def build_1d_cnn_lstm_model(
    input_shape: tuple, num_classes: int, dropout_rate: float
) -> Sequential:
    """
    Builds and compiles a CNN-LSTM model for multi-class classification.

    Args:
        input_shape (tuple): The shape of the input data (timesteps, features).
        num_classes (int): The number of output classes.

    Returns:
        model (Sequential): Compiled CNN-LSTM model.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv1D(filters=64, kernel_size=3, activation="relu"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(dropout_rate),
            LSTM(64, return_sequences=True),
            BatchNormalization(),
            Dropout(dropout_rate),
            LSTM(64),
            BatchNormalization(),
            Dropout(dropout_rate),
            Dense(64, activation="relu"),
            BatchNormalization(),
            Dropout(dropout_rate),
            Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def build_1d_cnn_lstm_model_v2(
    input_shape: tuple, num_classes: int, dropout_rate: float
) -> Sequential:
    """
    Builds and compiles an enhanced CNN-LSTM model for multi-class classification.

    Args:
        input_shape (tuple): The shape of the input data (timesteps, features).
        num_classes (int): The number of output classes.
        dropout_rate (float): The dropout rate for regularization.

    Returns:
        model (Sequential): Compiled CNN-LSTM model with improved capacity.
    """
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv1D(filters=128, kernel_size=3, activation="relu"),
            BatchNormalization(),
            MaxPooling1D(pool_size=2),
            Dropout(dropout_rate),
            LSTM(128, return_sequences=True),
            Dropout(dropout_rate),
            BatchNormalization(),
            LSTM(64),
            Dropout(dropout_rate),
            BatchNormalization(),
            Dense(128, activation="relu"),
            Dropout(dropout_rate),
            BatchNormalization(),
            Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def build_and_compile_model(
    input_shape: tuple,
    num_classes: int,
    model_type: str = "cnn",
    dropout_rate: float = 0.3,
    learning_rate: float = 0.001,
):
    """
    Build and compile a model of a specified type.

    Args:
        input_shape (tuple): The shape of the input data (timesteps, features).
        num_classes (int): The number of output classes.
        model_type (str): The type of model to build and compile.
                          Supported types: "cnn", "lstm", "gru".

    Returns:
        model (Sequential): Compiled model.
    """
    if model_type == "cnn":
        model = build_1d_cnn_model(input_shape, num_classes, dropout_rate)
    elif model_type == "lstm":
        model = build_1d_lstm_model(input_shape, num_classes, dropout_rate)
    elif model_type == "gru":
        model = build_1d_gru_model(input_shape, num_classes, dropout_rate)
    elif model_type == "cnn_lstm":
        model = build_1d_cnn_lstm_model(input_shape, num_classes, dropout_rate)
    elif model_type == "cnn_lstm_v2":
        model = build_1d_cnn_lstm_model_v2(input_shape, num_classes, dropout_rate)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    optimizer = Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"]
    )

    model.summary()

    return model

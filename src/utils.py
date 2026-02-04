import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.preprocessing import OneHotEncoder


def one_hot_encode_labels(y_train: np.ndarray, y_test: np.ndarray) -> tuple:
    """
    One-hot encode train and test labels.

    Args:
        y_train (np.ndarray): Train labels.
        y_test (np.ndarray): Test labels.

    Returns:
        tuple: One-hot encoded train and test labels.
    """
    encoder = OneHotEncoder(sparse_output=False)
    y_train_one_hot = encoder.fit_transform(y_train.reshape(-1, 1))
    y_test_one_hot = encoder.transform(y_test.reshape(-1, 1))
    return y_train_one_hot, y_test_one_hot


def export_to_tflite(model: tf.keras.Model, output_path: str = "model.tflite"):
    """
    Export a Keras model to TensorFlow Lite format.

    Args:
        model (Sequential): Trained Keras model.
        output_path (str): Path to save the TFLite model.

    Returns:
        None
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    tflite_model = converter.convert()
    with open(output_path, "wb") as f:
        f.write(tflite_model)
    print(f"Model successfully exported to {output_path}")


def evaluate_model(
    model: tf.keras.Model, X_test: np.ndarray, y_test_one_hot: np.ndarray
):
    """
    Evaluate a trained model and print a classification report.

    Args:
        model (Sequential): Trained Keras model.
        X_test (np.ndarray): Test input data.
        y_test_one_hot (np.ndarray): One-hot encoded test labels.

    Returns:
        None
    """
    y_pred_probs = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_test_one_hot, axis=1)
    report = classification_report(y_true_classes, y_pred_classes, digits=4)
    print(report)

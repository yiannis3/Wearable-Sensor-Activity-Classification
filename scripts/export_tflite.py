#!/usr/bin/env python3
"""Export a trained Keras model to TensorFlow Lite."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a Keras model to .tflite")
    parser.add_argument(
        "--keras-model",
        type=Path,
        default=Path("artifacts/model.keras"),
        help="Input Keras model path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/model.tflite"),
        help="Output TensorFlow Lite path.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.getenv("PDIOT_DATA_DIR", "data")),
        help="Data root (accepted for CLI consistency).",
    )
    parser.add_argument(
        "--model",
        choices=["cnn", "lstm", "gru", "cnn_lstm", "cnn_lstm_v2"],
        default="cnn",
        help="Model label for experiment tracking (not used for conversion).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Training epoch hint for run metadata (not used for conversion).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed hint for run metadata (not used for conversion).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import tensorflow as tf

    from src.utils import export_to_tflite

    if not args.keras_model.exists():
        raise FileNotFoundError(
            f"Keras model not found: {args.keras_model}. "
            "Run scripts/train.py first or pass --keras-model."
        )

    model = tf.keras.models.load_model(args.keras_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_to_tflite(model, str(args.output))


if __name__ == "__main__":
    main()


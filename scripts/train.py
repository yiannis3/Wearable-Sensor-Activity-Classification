#!/usr/bin/env python3
"""Train and evaluate an activity classification model."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a lightweight wearable sensor classifier."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.getenv("PDIOT_DATA_DIR", "data")),
        help="Dataset root. Supports either <data>/combined/... or <data>/Respeck/...",
    )
    parser.add_argument(
        "--category",
        choices=["dailyActivities", "respiratory"],
        default="dailyActivities",
        help="Activity category to train on.",
    )
    parser.add_argument(
        "--model",
        choices=["cnn", "lstm", "gru", "cnn_lstm", "cnn_lstm_v2"],
        default="cnn",
        help="Model architecture.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument(
        "--window-size", type=int, default=100, help="Sliding window size."
    )
    parser.add_argument(
        "--step-size", type=int, default=50, help="Sliding window step size."
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Test split ratio per activity."
    )
    parser.add_argument(
        "--dropout-rate", type=float, default=0.3, help="Dropout rate in the model."
    )
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="Adam learning rate."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--use-thingy",
        action="store_true",
        help="Include Thingy device data together with Respeck.",
    )
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        help="Enable optional Weights & Biases logging (uses WANDB_API_KEY env var).",
    )
    parser.add_argument(
        "--wandb-project",
        default="wearable-sensor-activity-classification",
        help="W&B project name when --use-wandb is enabled.",
    )
    parser.add_argument(
        "--save-model",
        type=Path,
        default=Path("artifacts/model.keras"),
        help="Path to save trained Keras model.",
    )
    parser.add_argument(
        "--export-path",
        type=Path,
        default=None,
        help="Optional output path for a TensorFlow Lite model (.tflite).",
    )
    return parser.parse_args()


def resolve_dataset_root(data_dir: Path) -> Path:
    direct_root = data_dir.expanduser().resolve()
    combined_root = (data_dir / "combined").expanduser().resolve()
    if (direct_root / "Respeck").exists():
        return direct_root
    if (combined_root / "Respeck").exists():
        return combined_root
    raise FileNotFoundError(
        f"Could not find dataset folders under {data_dir}. "
        "Expected either <data>/Respeck/... or <data>/combined/Respeck/..."
    )


def build_datasets(dataset_root: Path) -> dict[str, dict[str, Path]]:
    return {
        "Respeck": {
            "dailyActivities": dataset_root / "Respeck" / "DailyActivities",
            "respiratory": dataset_root / "Respeck" / "Respiratory",
        },
        "Thingy": {
            "dailyActivities": dataset_root / "Thingy",
        },
    }


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

    from src.data_loader import (
        activities,
        combine_data,
        load_and_preprocess_data,
        process_activity,
    )
    from src.models import build_and_compile_model
    from src.utils import evaluate_model, export_to_tflite, one_hot_encode_labels

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    if args.category == "respiratory" and args.use_thingy:
        raise ValueError("Thingy data is only available for dailyActivities.")

    dataset_root = resolve_dataset_root(args.data_dir)
    datasets = build_datasets(dataset_root)
    devices = ["Respeck", "Thingy"] if args.use_thingy else ["Respeck"]

    train_test_data = load_and_preprocess_data(
        devices=devices,
        datasets=datasets,
        activities=activities,
        process_activity=process_activity,
        window_size=args.window_size,
        step_size=args.step_size,
        test_size=args.test_size,
    )

    X_train, y_train = combine_data(train_test_data, "train", devices, args.category)
    X_test, y_test = combine_data(train_test_data, "test", devices, args.category)

    y_train_one_hot, y_test_one_hot = one_hot_encode_labels(y_train, y_test)
    input_shape = (X_train.shape[1], X_train.shape[2])
    num_classes = y_train_one_hot.shape[1]

    model = build_and_compile_model(
        input_shape=input_shape,
        num_classes=num_classes,
        model_type=args.model,
        dropout_rate=args.dropout_rate,
        learning_rate=args.learning_rate,
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.1, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    wandb_run = None
    if args.use_wandb:
        try:
            import wandb
            from wandb.integration.keras import WandbMetricsLogger
        except ImportError as exc:
            raise ImportError(
                "wandb is not installed. Install it or run without --use-wandb."
            ) from exc

        wandb.login()
        wandb_run = wandb.init(
            project=args.wandb_project,
            config={
                "category": args.category,
                "model": args.model,
                "devices": devices,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "window_size": args.window_size,
                "step_size": args.step_size,
                "test_size": args.test_size,
                "dropout_rate": args.dropout_rate,
                "learning_rate": args.learning_rate,
                "seed": args.seed,
            },
        )
        callbacks.insert(0, WandbMetricsLogger())

    history = model.fit(
        X_train,
        y_train_one_hot,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_test, y_test_one_hot),
        callbacks=callbacks,
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(X_test, y_test_one_hot, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    evaluate_model(model, X_test, y_test_one_hot)

    args.save_model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.save_model)
    print(f"Saved Keras model to {args.save_model}")

    if args.export_path is not None:
        args.export_path.parent.mkdir(parents=True, exist_ok=True)
        export_to_tflite(model, str(args.export_path))

    if args.use_wandb and wandb_run is not None:
        import wandb

        wandb.finish()

    return {
        "history": history.history,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "model_path": str(args.save_model),
    }


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()


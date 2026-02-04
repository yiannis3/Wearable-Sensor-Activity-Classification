# Wearable Sensor Activity Classification (ML Slice)

This repository is the machine-learning-only slice of a coursework group project for Principles and Design of IoT Systems (CW3 context). It trains lightweight deep learning models on wearable sensor streams and supports TensorFlow Lite export for on-device inference workflows.  
The repo is cleaned for local use and public sharing: no dataset, no report, and no embedded credentials.

## Repository Layout

- `src/` - core data loading, model definitions, and utility functions
- `scripts/` - CLI entry points for training/evaluation and TFLite export
- `notebooks/` - cleaned, local-only notebooks for lightweight experimentation
- `requirements.txt` - minimal runtime dependencies

## Setup

Tested with Python 3.11.

```bash
python -m pip install -r requirements.txt
```

## Data

Dataset files are **not included**. Place your own data under `data/` (ignored by git), or set a custom location:

- Environment variable: `PDIOT_DATA_DIR=/path/to/data`
- CLI flag: `--data-dir /path/to/data`

Expected layout under your data root:

```text
combined/
  Respeck/
    DailyActivities/
    Respiratory/
  Thingy/
```

(`scripts/train.py` also accepts data roots where `Respeck/` exists directly without the `combined/` wrapper.)

## Train and Evaluate

```bash
python scripts/train.py --data-dir data --model cnn --epochs 20 --seed 42
```

Common options:

- `--data-dir` dataset location (or use `PDIOT_DATA_DIR`)
- `--model` one of `cnn`, `lstm`, `gru`, `cnn_lstm`, `cnn_lstm_v2`
- `--epochs` number of training epochs
- `--seed` random seed

The script saves a Keras model to `artifacts/model.keras` by default.

## Export to TensorFlow Lite

```bash
python scripts/export_tflite.py --keras-model artifacts/model.keras --output artifacts/model.tflite
```

## Optional Weights & Biases

W&B logging is optional. If you want it:

```bash
export WANDB_API_KEY=your_key_here
python scripts/train.py --use-wandb
```

No API keys are stored in this repository.

## Notes

- Coursework report and raw datasets are intentionally not included.
- This repo is focused on reproducible local ML workflow and model export only.

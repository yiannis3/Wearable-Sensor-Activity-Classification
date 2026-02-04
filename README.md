# Wearable Sensor Activity Classification (ML Component)

This repository contains the machine learning component of a coursework group project for **Principles and Design of IoT Systems**. The full project built an **Android app** that consumes wearable sensor streams (accelerometer/IMU and respiration-related signals) and performs **on-device classification** for daily activities and social/respiratory events. This repository focuses on the ML side: **model training, evaluation, and TensorFlow Lite export** to support on-device inference.

Cleaned for public sharing: **no dataset, no full report, and no embedded credentials**.

## Models
Lightweight deep learning architectures were compared (`cnn`, `lstm`, `gru`, `cnn_lstm`, `cnn_lstm_v2`). The headline results below correspond to the **DeepConv-GRU** model (DeepConv + GRU), selected for its accuracy/efficiency trade-off and exported to TensorFlow Lite.

## Results (reported)
DeepConv-GRU achieved:
- Real-time accuracy: **90.0%** (daily activities), **72.5%** (social signals), about **3s** end-to-end latency
- Offline accuracy: **97.0%** (daily activities), **89.0%** (social signals)
- 5-fold cross-validation (average): **98.26%** (daily activities), **85.92%** (social signals)

## Example classes
- Daily activities: sitting/standing; normal walking; running; ascending/descending stairs; shuffle-walking; lying down (back/left/right/stomach); miscellaneous movement.
- Social/respiratory signals: breathing normally; coughing; hyperventilating; other (e.g., talking/laughing/eating/singing).

## Repository layout
- `src/` core code (data loading, model definitions, utilities)
- `scripts/` training/evaluation and TFLite export helpers
- `notebooks/` optional local notebooks

## Data and report
The original dataset and coursework report are intentionally **not included**, so this repository is not runnable out-of-the-box. It is provided as a cleaned reference implementation of the ML workflow used in the project.

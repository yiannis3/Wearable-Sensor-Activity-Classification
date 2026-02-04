from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

activities = {
    "dailyActivities": {
        "ascending": 0,
        "descending": 1,
        "lyingBack": 2,
        "lyingLeft": 3,
        "lyingRight": 4,
        "lyingStomach": 5,
        "miscMovement": 6,
        "normalWalking": 7,
        "running": 8,
        "shuffleWalking": 9,
        "sittingStanding": 10,
    },
    "respiratory": {
        "breathingNormally": 0,
        "coughing": 1,
        "hyperventilation": 2,
        "other": 3,
    },
}


def load_files_from_folder(folder_path: str) -> list:
    """
    Load all CSV files from a folder and return a list of file paths.

    Parameters:
    folder_path (str): The path to the folder containing CSV files.

    Returns:
    list: A list of file paths for all CSV files in the folder.
    """

    folder_path = Path(folder_path)

    file_paths = [file for file in folder_path.glob("*.csv")]

    return file_paths


def split_files(file_list: list, test_size: float = 0.2) -> tuple:
    """
    Split the list of files into training and test sets.

    Parameters:
    file_list (list): List of file paths to be split into train and test sets.
    test_size (float): The proportion of files to allocate to the test set.
                       Default is 0.2, meaning 20% of the files will be used for testing.

    Returns:
    tuple:
        - train_files (list): List of file paths for the training set.
        - test_files (list): List of file paths for the test set.
    """

    train_files, test_files = train_test_split(
        file_list, test_size=test_size, shuffle=True
    )

    return train_files, test_files


def load_and_apply_sliding_windows(
    file_paths: list, window_size: int, step_size: int, label: int
) -> tuple:
    """
    Load the data from each file, apply sliding windows, and return the windows and labels.

    Parameters:
    file_paths (list): List of file paths to CSV files. Each file contains sensor data (e.g., accelerometer, gyroscope).
    window_size (int): The size of each sliding window (number of time steps).
    step_size (int): The step size (stride) between consecutive windows.
    label (int or str): The label for the activity corresponding to the folder.
                        This label will be assigned to each sliding window extracted from the data.

    Returns:
    tuple:
        - windows (numpy.ndarray): A 3D array of sliding windows, where each window has the shape
                                   (num_windows, window_size, num_features).
        - labels (numpy.ndarray): A 1D array of labels, where each label corresponds to a sliding window.
    """
    windows = []
    labels = []

    for file_path in file_paths:
        data = pd.read_csv(file_path)

        features = [col for col in data.columns if "accel" in col]
        data = data[features].to_numpy()

        num_samples, _ = data.shape

        for i in range(0, num_samples - window_size + 1, step_size):
            window = data[i : i + window_size, :]
            windows.append(window)
            labels.append(label)

    return np.array(windows), np.array(labels)


def process_activity(
    activity: str,
    label: int,
    dataset_path: str,
    window_size: int = 50,
    step_size: int = 50,
    test_size: float = 0.2,
) -> tuple:
    """
    Processes an activity folder by loading the file list, splitting them into
    train and test sets, and applying sliding windows to the files.

    Args:
        activity (str): Name of the activity (folder name). This refers to the specific physical activity
                        like 'walking', 'running', etc.
        label (int): Numeric label corresponding to the activity, used for classification.
        dataset_path (str): Base path where the activity folders are located.
        window_size (int): Size of the sliding window, i.e., the number of time steps included in each window.
                           Default is 50.
        step_size (int): Step size for the sliding window, i.e., how far the window moves along the data.
                         Default is 50 (no overlap between windows).
        test_size (float): Proportion of files to use for testing. Default is 0.2, meaning 20% of files will
                           be allocated to the test set.

    Returns:
        tuple:
            - train_windows (numpy.ndarray): Sliding windows from the training files.
            - train_labels (numpy.ndarray): Corresponding labels for the training windows.
            - test_windows (numpy.ndarray): Sliding windows from the test files.
            - test_labels (numpy.ndarray): Corresponding labels for the test windows.
    """
    dataset_path = Path(dataset_path)
    folder_path = dataset_path / activity

    file_list = load_files_from_folder(folder_path)
    train_files, test_files = split_files(file_list, test_size=test_size)

    train_windows, train_labels = load_and_apply_sliding_windows(
        train_files, window_size, step_size, label
    )

    test_windows, test_labels = load_and_apply_sliding_windows(
        test_files, window_size, step_size, label
    )

    return train_windows, train_labels, test_windows, test_labels


def load_and_preprocess_data(
    devices: list,
    datasets: dict,
    activities: dict,
    process_activity: callable,
    window_size: int = 50,
    step_size: int = 50,
    test_size: float = 0.2,
):
    """
    Load and preprocess data for specified devices and activities.

    Args:
        enabled_devices (list): List of devices to include (e.g., ["Respeck"]).
        datasets (dict): Dictionary specifying dataset paths for each device and category.
        activities (dict): Dictionary mapping activity categories to labels.
        process_activity (callable): Function to process activities into train/test splits.

    Returns:
        dict: Nested dictionary of preprocessed data (train and test splits).
    """
    train_test_data = {}
    for device in devices:
        if device not in datasets:
            raise ValueError(f"Device {device} not found in datasets definition.")
        train_test_data[device] = {}
        for category, dataset_path in datasets[device].items():
            train_test_data[device][category] = {}
            for activity, label in activities[category].items():
                train_test_data[device][category][activity] = {}
                (
                    train_test_data[device][category][activity]["train_windows"],
                    train_test_data[device][category][activity]["train_labels"],
                    train_test_data[device][category][activity]["test_windows"],
                    train_test_data[device][category][activity]["test_labels"],
                ) = process_activity(
                    activity, label, dataset_path, window_size, step_size, test_size
                )
    return train_test_data


def combine_data(
    train_test_data: dict, data_type: str, devices: list, category: str
) -> tuple:
    """
    Combines the sliding windows and labels for multiple devices and a specific category into a single array.

    Args:
        train_test_data (dict): Nested dictionary containing sliding window data for devices, categories, and activities.
        data_type (str): Either 'train' or 'test'.
        devices (list): List of devices to combine data for (e.g., ['Respeck', 'Thingy']).
        category (str): The category to combine data for (e.g., 'dailyActivities').

    Returns:
        tuple:
            - windows (numpy.ndarray): Combined windows for all specified devices and the given category.
            - labels (numpy.ndarray): Combined labels for all specified devices and the given category.
    """
    windows_by_device = []
    labels_by_device = []

    for device in devices:
        device_windows = []
        device_labels = []

        for _, data in train_test_data[device][category].items():
            if not data[f"{data_type}_windows"].size:
                continue
            device_windows.append(data[f"{data_type}_windows"])
            device_labels.append(data[f"{data_type}_labels"])

        device_windows = np.concatenate(device_windows, axis=0)
        device_labels = np.concatenate(device_labels, axis=0)

        windows_by_device.append(device_windows)
        labels_by_device.append(device_labels)

    max_entries = max(w.shape[0] for w in windows_by_device)

    oversampled_windows = [oversample_data(w, max_entries) for w in windows_by_device]
    oversampled_labels = [oversample_data(la, max_entries) for la in labels_by_device]

    combined_windows = np.concatenate(oversampled_windows, axis=2)
    combined_labels = oversampled_labels[0]

    return combined_windows, np.array(combined_labels)


def oversample_data(data, target_size):
    """
    Oversample data to match the target size.

    Args:
        data (numpy.ndarray): Dataset to oversample.
        target_size (int): Target size to match.

    Returns:
        numpy.ndarray: Oversampled dataset.
    """
    current_size = data.shape[0]
    if current_size >= target_size:
        return data
    return resample(data, n_samples=target_size, random_state=42)

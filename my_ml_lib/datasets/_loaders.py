import numpy as np
import pandas as pd
import os  # Useful for joining paths

class DatasetNotFoundError(Exception):
    """Custom exception for when a dataset file is not found."""
    pass


def load_spambase(data_folder="data", filename="spambase.data", download_url=None):
    file_path = os.path.join(data_folder, filename)
    if not os.path.exists(file_path):
        raise DatasetNotFoundError(
            f"Dataset file not found at {file_path}. "
            f"Please download it from the UCI ML Repository and place it in the '{data_folder}' directory."
        )

    # TODO: Load data using np.loadtxt or pd.read_csv
    try:
        data = pd.read_csv(file_path, header=None)
        data = data.to_numpy()
        X, y = data[:, :-1], data[:, -1]
    except Exception as e:
        raise RuntimeError(f"Error while loading Spambase data: {e}")

    return X, y  # Loaded data as numpy arrays


def load_fashion_mnist(data_folder="data", train_filename="fashion-mnist_train.csv",
                       test_filename="fashion-mnist_test.csv", kind='train', normalize=True):
    if kind == 'train':
        filename = train_filename
    elif kind == 'test':
        filename = test_filename
    else:
        raise ValueError("kind must be 'train' or 'test'")

    file_path = os.path.join(data_folder, filename)
    if not os.path.exists(file_path):
        raise DatasetNotFoundError(
            f"Dataset file not found at {file_path}. "
            f"Please download the Fashion MNIST CSV files and place them in the '{data_folder}' directory."
        )
    try:
        df = pd.read_csv(file_path)
        y = df['label'].to_numpy()
        X = df.drop(columns=['label']).to_numpy().astype(np.float32)
        if normalize:
            X /= 255.0
    except Exception as e:
        raise RuntimeError(f"Error while loading Fashion-MNIST data: {e}")

    return X, y  

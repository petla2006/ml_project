import numpy as np

def train_test_split(X, y, test_size=0.2, shuffle=True, random_state=None):
    """
    Split X and y arrays into random train and test subsets.

    Args:
        X (array-like): Feature data, shape (n_samples, n_features).
        y (array-like): Target labels, shape (n_samples,).
        test_size (float or int): Proportion (0.0-1.0) or absolute number for the test split.
        shuffle (bool): Whether to shuffle data before splitting.
        random_state (int, optional): Seed for shuffling reproducibility.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    n_samples = X.shape[0]
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of samples.")

    if isinstance(test_size, float):
        if not (0 < test_size < 1):
            raise ValueError("test_size as float must be between 0 and 1.")
        n_test = int(np.floor(n_samples * test_size))
    elif isinstance(test_size, int):
        if test_size <= 0 or test_size >= n_samples:
            raise ValueError("test_size as int must be between 1 and n_samples-1.")
        n_test = test_size
    else:
        raise TypeError("test_size must be a float or int.")
    n_train = n_samples - n_test

    indices = np.arange(n_samples)
    if shuffle:
        np.random.seed(random_state) 
        np.random.shuffle(indices)

    train_indices = indices[:n_train]
    test_indices = indices[n_train:]

    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    return X_train, X_test, y_train, y_test


def train_test_val_split(X, y,
                         train_size=0.7,
                         val_size=0.15,
                         test_size=0.15,
                         shuffle=True,
                         random_state=None):
    """
    Split X and y arrays into random train, validation, and test subsets.

    Args:
        X (array-like): Feature data, shape (n_samples, n_features).
        y (array-like): Target labels, shape (n_samples,).
        train_size (float): Proportion for the train split (0.0 to 1.0).
        val_size (float): Proportion for the validation split (0.0 to 1.0).
        test_size (float): Proportion for the test split (0.0 to 1.0). Must sum to 1.0.
        shuffle (bool): Whether to shuffle data before splitting.
        random_state (int, optional): Seed for shuffling reproducibility.

    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    n_samples = X.shape[0]
    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must have the same number of samples.")

    if not all(isinstance(v, float) and 0 < v < 1 for v in [train_size, val_size, test_size]):
        raise ValueError("train_size, val_size, and test_size must all be floats between 0 and 1.")
    if not np.isclose(train_size + val_size + test_size, 1.0, atol=1e-6):
        raise ValueError("train_size + val_size + test_size must sum to 1.0.")

    n_train = int(np.floor(n_samples * train_size))
    n_val = int(np.floor(n_samples * val_size))
    n_test = n_samples - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError("Each split must contain at least one sample.")

    indices = np.arange(n_samples)
    if shuffle:
        np.random.seed(random_state)  
        np.random.shuffle(indices)

    # Split Indices
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]

    #  Split Arrays 
    X_train, X_val, X_test = X[train_indices], X[val_indices], X[test_indices]
    y_train, y_val, y_test = y[train_indices], y[val_indices], y[test_indices]

    return X_train, X_val, X_test, y_train, y_val, y_test

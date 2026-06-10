import numpy as np

class LeastSquaresClassifier:
    """
    Classifier using the least squares approach.

    Fits a linear model by minimizing the squared error between
    predictions and target labels (e.g., encoded as +1/-1 or one-hot).
    Prediction is typically based on the sign or argmax of the output.
    """
    def __init__(self):
        self.w_ = None # Weight vector (including bias)

    def fit(self, X, y):
        """
        Fit the least squares classifier model.

        Args:
            X (np.ndarray): Training vectors, shape (n_samples, n_features).
            y (np.ndarray): Target values (class labels), shape (n_samples,).
        """
        # TODO: Implement the least squares fitting logic (from A1/A2 if covered).
        # 1. Choose a target encoding T for the labels y (e.g., +1/-1 or one-hot).
        # 2. Augment X with a bias column.
        # 3. Solve for weights using the normal equation: w = (X^T X)^(-1) X^T T
        #    Or use np.linalg.pinv for stability: w = pinv(X) @ T
        
        n_samples, n_features = X.shape
        self.classes_ = np.unique(y)

        if len(self.classes_) != 2:
            raise ValueError("This LeastSquaresClassifier implementation supports only binary classification.")

        y_encoded = np.where(y == self.classes_[1], 1, -1)

        # Augment X with a bias term
        X_augmented = np.hstack([np.ones((n_samples, 1)), X])

        self.w_ = np.linalg.pinv(X_augmented) @ y_encoded
        

        return self

    def predict(self, X):
        """
        Predict class labels for samples in X.

        Args:
            X (np.ndarray): Samples, shape (n_samples, n_features).

        Returns:
            np.ndarray: Predicted class labels, shape (n_samples,).
        """
        if self.w_ is None:
            raise RuntimeError("Model is not fitted yet.")

        # TODO: Implement prediction logic.
        # 1. Augment X with a bias column.
        # 2. Calculate scores: scores = X_augmented @ self.w_
        # 3. Determine predicted class based on scores (e.g., sign for binary, argmax for multi-class)
        # 4. Map back to original class labels.

        X_augmented = np.hstack([np.ones((X.shape[0], 1)), X])
        scores = X_augmented @ self.w_
        predictions = np.where(scores > 0, self.classes_[1], self.classes_[0])
        
        return predictions

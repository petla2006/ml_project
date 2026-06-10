import numpy as np

class Perceptron:
    """
    Perceptron classifier.

    Simple algorithm for binary linear classification.
    Uses iterative updates based on misclassified points.
    """
    def __init__(self, learning_rate=0.01, max_iters=1000, random_state=None):
        self.learning_rate = learning_rate
        self.max_iters = max_iters
        self.random_state = random_state
        self.w_ = None 
        self.errors_ = [] 

    def fit(self, X, y):
       
        # TODO: Implement the Perceptron learning algorithm (Pocket algorithm recommended).
        # 1. Initialize weights (e.g., randomly or to zeros). Include bias.
        # 2. Augment X with bias column.
        # 3. Ensure y labels are appropriate (+1/-1 often used).
        # 4. Iterate up to max_iters:
        #    - Loop through samples (or shuffled samples).
        #    - Make a prediction using the current weights.
        #    - If misclassified, update weights: w = w + learning_rate * (y_true - y_pred) * x
        #    - Optionally, implement Pocket algorithm: keep track of the weights
        #      that achieved the lowest misclassification rate so far.
        rng = np.random.RandomState(self.random_state)

        n_samples, n_features = X.shape
        # Augment X with bias column
        X_augmented = np.hstack([np.ones((n_samples, 1)), X])

        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("This Perceptron implementation supports only binary classification.")
        if set(self.classes_) == {0, 1}:
            y_encoded = np.where(y == 1, 1, -1)
        else:
            y_encoded = y.copy()

        self.w_ = rng.normal(loc=0.0, scale=0.01, size=X_augmented.shape[1])

        best_w = self.w_.copy()
        best_error = np.inf
        self.errors_ = []

        for _ in range(self.max_iters):
            errors = 0
            indices = rng.permutation(n_samples)
            for i in indices:
                xi = X_augmented[i]
                y_pred = np.sign(np.dot(xi, self.w_))
                if y_pred == 0:
                    y_pred = 1  
                if y_pred != y_encoded[i]:
                    # w = w + learning_rate * y_i * x_i
                    self.w_ += self.learning_rate * y_encoded[i] * xi
                    errors += 1

            self.errors_.append(errors)

            # keep the best weights with lowest error
            if errors < best_error:
                best_error = errors
                best_w = self.w_.copy()

            if errors == 0:
                break

        self.w_ = best_w
       

        return self

    def _predict_raw(self, X):
        """Calculate net input (scores)."""
        # Augment X
        X_augmented = np.hstack([np.ones((X.shape[0], 1)), X])
        return X_augmented @ self.w_

    def predict(self, X):
        """
        Return class label after unit step.

        Args:
            X (np.ndarray): Samples, shape (n_samples, n_features).

        Returns:
            np.ndarray: Predicted class labels (e.g., 0/1 or -1/1 depending on fit).
        """
        if self.w_ is None:
            raise RuntimeError("Model is not fitted yet.")

        # TODO: Apply activation function (step function) to raw predictions.
        # Map output to the format used during training (e.g., 0/1 or -1/1).
        scores = self._predict_raw(X)
        predictions = np.where(scores >= 0.0, 1, -1) 

        if set(self.classes_) == {0, 1}:
            predictions = np.where(predictions == 1, 1, 0)
        return predictions

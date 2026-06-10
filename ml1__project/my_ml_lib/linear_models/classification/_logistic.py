import numpy as np

class LogisticRegression:
    """
    L2-Regularized Logistic Regression classifier using Mini-Batch SGD.
    """

    def __init__(self, alpha=0.01, epochs=50, lr=0.01, batch_size=64,
                 fit_intercept=True, random_state=None):
       
        self.alpha = alpha
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.fit_intercept = fit_intercept
        self.random_state = random_state
        self.w_ = None

    def _sigmoid(self, z):
        """Numerically stable sigmoid."""
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def _add_intercept(self, X):
        if not self.fit_intercept:
            return X
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        # Adding intercept term
        X_aug = self._add_intercept(X)
        n_samples, n_features_aug = X_aug.shape

        # Initializing weights
        self.w_ = np.zeros(n_features_aug)

        if self.random_state is not None:
            np.random.seed(self.random_state)

        for _ in range(self.epochs):
            indices = np.random.permutation(n_samples)
            X_shuffled = X_aug[indices]
            y_shuffled = y[indices]

            for i in range(0, n_samples, self.batch_size):
                X_batch = X_shuffled[i:i + self.batch_size]
                y_batch = y_shuffled[i:i + self.batch_size]

                h = self._sigmoid(X_batch @ self.w_)

                # Gradients of BCE + L2 regularization
                gradient = (1 / X_batch.shape[0]) * (X_batch.T @ (h - y_batch))

                if self.fit_intercept:
                    gradient[1:] += self.alpha * self.w_[1:]
                else:
                    gradient += self.alpha * self.w_

                
                self.w_ -= self.lr * gradient

        return self

    def predict_proba(self, X):
        if self.w_ is None:
            raise RuntimeError("Model is not fitted yet.")

        X_aug = self._add_intercept(X)
        prob_y1 = self._sigmoid(X_aug @ self.w_)
        prob_y0 = 1 - prob_y1
        return np.column_stack([prob_y0, prob_y1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def score(self, X, y):
        return np.mean(self.predict(X) == y)
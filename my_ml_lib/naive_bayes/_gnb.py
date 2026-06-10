import numpy as np

class GaussianNaiveBayes:
    """
    Gaussian Naive Bayes (GNB) classifier.

    Assumes features are conditionally independent given the class,
    and each feature follows a Gaussian distribution within each class.
    """
    def __init__(self):
        self.classes_ = None
        self.class_priors_ = None # P(y=k)
        self.theta_ = None 
        self.var_ = None  
        self.epsilon_ = 1e-9 # prevents dividing by zero in variance

    def fit(self, X, y):
        """
        Fit Gaussian Naive Bayes according to X, y.

        Args:
            X (np.ndarray): Training vectors, shape (n_samples, n_features).
            y (np.ndarray): Target values (class labels), shape (n_samples,).
        """
        # TODO: Implement GNB fitting logic from A2.
        # 1. Find unique classes: self.classes_ = np.unique(y)
        # 2. Calculate class priors: self.class_priors_
        # 3. Calculate mean (self.theta_) and variance (self.var_) for each feature in each class.
        #    Remember to add self.epsilon_ to the variance.
        print("GaussianNaiveBayes: Fit method needs implementation.")
        self.classes_ = np.unique(y) if y is not None else np.array([])
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        self.class_priors_ = np.zeros(n_classes)
        self.theta_ = np.zeros((n_classes, n_features))
        self.var_ = np.zeros((n_classes, n_features))

        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_priors_[i] = X_c.shape[0] / X.shape[0]
            self.theta_[i, :] = np.mean(X_c, axis=0)
            self.var_[i, :] = np.var(X_c, axis=0) + self.epsilon_

        return self

    def _gaussian_log_pdf(self, X, class_idx):
        mean = self.theta_[class_idx]
        var = self.var_[class_idx]
        # TODO: Implement Gaussian log PDF calculation
        # log P(x_j | y=k) = -0.5 * log(2*pi*var_j) - 0.5 * ((X_j - mean_j)^2 / var_j)
        print("GNB: _gaussian_log_pdf needs implementation.")
        n_features = X.shape[1]
        log_prob = -0.5 * np.sum(np.log(2. * np.pi * var)) \
                   - 0.5 * np.sum(((X - mean) ** 2) / var, axis=1)
        return log_prob 

    def predict_log_proba(self, X):
        """
        Calculate log probability estimates for samples in X.

    'PolynomialF
        Args:
            X (np.ndarray): Samples, shape (n_samples, n_features).

        Returns:
            np.ndarray: Log probability of samples for each class, shape (n_samples, n_classes).
        """
        if self.classes_ is None:
            raise RuntimeError("Model is not fitted yet.")

        # TODO: Implement log probability prediction.
        # For each class k:
        #   log P(y=k | x) proportional to log P(x | y=k) + log P(y=k)
        #   log P(x | y=k) = sum over features j [ log P(x_j | y=k) ] (due to naive assumption)
        #   Use _gaussian_log_pdf for each feature's contribution.
        print("GaussianNaiveBayes: predict_log_proba needs implementation.")
        joint_log_likelihood = np.zeros((X.shape[0], len(self.classes_)))
        for i, k in enumerate(self.classes_):
            class_conditional_log_prob = self._gaussian_log_pdf(X, i)
            joint_log_likelihood[:, i] = np.log(self.class_priors_[i]) + class_conditional_log_prob
        return joint_log_likelihood

    def predict_proba(self, X):
        """
        Calculate probability estimates for samples in X.

        Args:
            X (np.ndarray): Samples, shape (n_samples, n_features).

        Returns:
            np.ndarray: Probability of samples for each class, shape (n_samples, n_classes).
        """
        log_proba = self.predict_log_proba(X)
 
        print("GaussianNaiveBayes: predict_proba needs implementation.")
        max_log_proba = np.max(log_proba, axis=1, keepdims=True)
        exp_log = np.exp(log_proba - max_log_proba)
        proba = exp_log / np.sum(exp_log, axis=1, keepdims=True)
        return proba

    def predict(self, X):
        """
        Perform classification on samples in X.

        Args:
            X (np.ndarray): Samples, shape (n_samples, n_features).

        Returns:
            np.ndarray: Predicted class labels, shape (n_samples,).
        """
        log_proba = self.predict_log_proba(X)

        print("GaussianNaiveBayes: Predict method needs implementation.")
        return self.classes_[np.argmax(log_proba, axis=1)]

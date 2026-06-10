import numpy as np

class BayesianRegression:
    """
    Bayesian Linear Regression with Gaussian basis functions.

    Assumes a Gaussian likelihood and a Gaussian prior on weights.
    Computes the posterior distribution over weights and the
    posterior predictive distribution. (Based on A2 logic).
    """
    def __init__(self, n_basis=25, basis_sigma_fraction=0.1, alpha=1.0, beta=100.0):
        """
        Args:
            n_basis (int): Number of Gaussian basis functions (including bias).
            basis_sigma_fraction (float): Width sigma as fraction of center spacing.
            alpha (float): Precision of the Gaussian prior on weights (1/variance).
            beta (float): Precision of the Gaussian likelihood noise (1/variance).
        """
        self.n_basis = n_basis
        self.basis_sigma_fraction = basis_sigma_fraction
        self.alpha = alpha
        self.beta = beta

        self.basis_centers_ = None
        self.basis_sigma_ = None

        self.posterior_mean_ = None 
        self.posterior_cov_ = None  

    def _gaussian_basis(self, X):
        """Transforms input X using Gaussian basis functions."""
        if self.basis_centers_ is None or self.basis_sigma_ is None:
             raise RuntimeError("Basis functions parameters not set. Call fit first.")
        # TODO: Implement the Gaussian basis transformation from A2.
        # phi_j(x) = exp(- (x - mu_j)^2 / (2*sigma^2))
        # Handle the bias term (phi_0 = 1).
        # Output should be Phi(X) of shape (n_samples, n_basis)
        X = np.atleast_2d(X)
        n_samples = X.shape[0]

        Phi = np.ones((n_samples, self.n_basis))

        for j, mu_j in enumerate(self.basis_centers_):
            Phi[:, j + 1] = np.exp(-0.5 * ((X[:, 0] - mu_j) ** 2) / (self.basis_sigma_ ** 2))
        return Phi

    def fit(self, X, y):
        """
        Compute the posterior distribution over weights.

        Args:
            X (np.ndarray): Training input vectors, shape (n_samples, n_features=1).
                            (Assuming 1D input based on A2 sine example).
            y (np.ndarray): Target values, shape (n_samples,).
        """
        # TODO: Implement Bayesian regression fitting logic from A2.
        # 1. Determine basis function centers (mu_j) and width (sigma) based on X range.
        #    Store them in self.basis_centers_ and self.basis_sigma_.
        # 2. Transform X using basis functions: Phi = self._gaussian_basis(X)
        # 3. Calculate posterior covariance S_N:
        #    S_N_inv = alpha * I + beta * Phi^T @ Phi
        #    S_N = inv(S_N_inv)
        # 4. Calculate posterior mean m_N:
        #    m_N = beta * S_N @ Phi^T @ y

        X = np.atleast_2d(X)
        y = np.asarray(y).ravel()
        n_samples = X.shape[0]

        x_min, x_max = np.min(X), np.max(X)
        centers = np.linspace(x_min, x_max, self.n_basis - 1)
        spacing = centers[1] - centers[0] if len(centers) > 1 else 1.0
        sigma = self.basis_sigma_fraction * spacing

        self.basis_centers_ = centers
        self.basis_sigma_ = sigma

        Phi = self._gaussian_basis(X)

        # posterior covariance
        S_N_inv = self.alpha * np.eye(self.n_basis) + self.beta * (Phi.T @ Phi)
        self.posterior_cov_ = np.linalg.inv(S_N_inv)

        # posterior mean
        self.posterior_mean_ = self.beta * self.posterior_cov_ @ Phi.T @ y

        return self

    def predict_dist(self, X):
        """
        Compute the posterior predictive distribution for new inputs X.

        Args:
            X (np.ndarray): New input vectors, shape (n_samples, n_features=1).

        Returns:
            tuple: (predictive_mean, predictive_variance) numpy arrays, both shape (n_samples,).
                   predictive_variance is s^2(x), not std dev s(x).
        """
        if self.posterior_mean_ is None or self.posterior_cov_ is None:
             raise RuntimeError("Model is not fitted yet.")

        # TODO: Implement posterior predictive distribution calculation from A2.
        # 1. Transform X using basis functions: Phi_new = self._gaussian_basis(X)
        # 2. Calculate predictive mean: m(x) = Phi_new @ m_N
        # 3. Calculate predictive variance: s^2(x) = 1/beta + diag(Phi_new @ S_N @ Phi_new^T)
        X = np.atleast_2d(X)
        Phi_new = self._gaussian_basis(X)
        pred_mean = Phi_new @ self.posterior_mean_
        pred_var = (1.0 / self.beta) + np.sum((Phi_new @ self.posterior_cov_) * Phi_new, axis=1)
        return pred_mean, pred_var

    def predict(self, X):
        """
        Predict target values using the mean of the posterior predictive distribution.

        Args:
            X (np.ndarray): New input vectors, shape (n_samples, n_features=1).

        Returns:
            np.ndarray: Predicted values (mean of predictive distribution), shape (n_samples,).
        """
        pred_mean, _ = self.predict_dist(X)
        return pred_mean

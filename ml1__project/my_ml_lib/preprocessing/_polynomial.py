import numpy as np
from itertools import combinations_with_replacement

class PolynomialFeatures:
    def __init__(self, degree=2, include_bias=True):
        self.degree = degree
        self.include_bias = include_bias

    def fit(self, X, y=None):

        self.n_input_features_ = X.shape[1]
        return self

    def transform(self, X):
        
        # TODO: Generate polynomial features up to self.degree
        # Remember to handle include_bias
        # Example for degree 2, include_bias=True, X = [a, b]
        # Output should be [1, a, b, a^2, ab, b^2]
        # Consider using sklearn's implementation as a reference for a robust solution
        
        n_samples, n_features = X.shape
        features = []

        if self.include_bias:
            features.append(np.ones((n_samples, 1)))


        for deg in range(1, self.degree + 1):
            for comb in combinations_with_replacement(range(n_features), deg):

                new_feature = np.prod(X[:, comb], axis=1, keepdims=True)
                features.append(new_feature)

        X_poly = np.hstack(features)

        return X_poly

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

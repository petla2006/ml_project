import numpy as np

def make_noisy_sine(n_samples=100, noise=0.1, random_state=None):
   
    if random_state is not None:
        np.random.seed(random_state)

    # Generates evenly spaced values between 0 and 2π
    X = np.linspace(0, 2 * np.pi, n_samples).reshape(-1, 1)

    y = np.sin(X).ravel() + np.random.normal(0, noise, n_samples)

    return X, y

# run_spam_experiment.py
import numpy as np
import os

try:
    from my_ml_lib.datasets import load_spambase, DatasetNotFoundError
    from my_ml_lib.preprocessing import StandardScaler
    from my_ml_lib.linear_models.classification import LogisticRegression
    from my_ml_lib.model_selection import KFold, train_test_split
except ImportError as e:
    print(f"Error importing library components: {e}")
    exit()



DATA_FOLDER = "data/"
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_SPLITS_CV = 5

ALPHAS_TO_TEST = [0.01, 0.1, 1, 10, 100]
 
EPOCHS = 50
LEARNING_RATE = 0.01
BATCH_SIZE = 64


try:
    X, y = load_spambase(DATA_FOLDER)
    print(f"Loaded Spambase dataset: X={X.shape}, y={y.shape}")
except DatasetNotFoundError:
    print("ERROR: spambase.data not found in 'data/' folder.")
    exit()


#  Train/Test Split 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, shuffle=True, random_state=RANDOM_STATE
)

print(f"Train shapes: X={X_train.shape}, y={y_train.shape}")
print(f"Test shapes:  X={X_test.shape}, y={y_test.shape}")


def find_best_alpha(X_train_cv, y_train_cv, alphas, n_splits, random_state):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    alpha_errors = {}
    best_alpha = None
    best_cv_error = np.inf

    for alpha in alphas:
        cv_errors = []

        for train_idx, val_idx in kf.split(X_train_cv):
            X_tr, X_val = X_train_cv[train_idx], X_train_cv[val_idx]
            y_tr, y_val = y_train_cv[train_idx], y_train_cv[val_idx]

            model = LogisticRegression(
                alpha=alpha,
                epochs=EPOCHS,
                lr=LEARNING_RATE,
                batch_size=BATCH_SIZE,
                fit_intercept=True,
                random_state=random_state
            )

            model.fit(X_tr, y_tr)
            val_error = 1.0 - model.score(X_val, y_val)
            cv_errors.append(val_error)

        avg_error = np.mean(cv_errors)
        alpha_errors[alpha] = avg_error

        if avg_error < best_cv_error:
            best_cv_error = avg_error
            best_alpha = alpha

    return best_alpha, alpha_errors


print("\n--- Raw Data ---")
best_alpha_raw, raw_alpha_errors = find_best_alpha(X_train, y_train, ALPHAS_TO_TEST, N_SPLITS_CV, RANDOM_STATE)

print("\nCross-Validation Results (Raw Data):")
print("Alpha | CV Error")
for alpha, err in raw_alpha_errors.items():
    print(f"{alpha:<5} | {err:.4f}")

print(f"\nBest alpha (raw): {best_alpha_raw}")

raw_model = LogisticRegression(alpha=best_alpha_raw, epochs=EPOCHS, lr=LEARNING_RATE, batch_size=BATCH_SIZE)
raw_model.fit(X_train, y_train)

train_error_raw = 1.0 - raw_model.score(X_train, y_train)
test_error_raw = 1.0 - raw_model.score(X_test, y_test)


print("\n--- Standardized Data ---")

scaler = StandardScaler()
scaler.fit(X_train)

X_train_std = scaler.transform(X_train)
X_test_std = scaler.transform(X_test)

best_alpha_std, std_alpha_errors = find_best_alpha(X_train_std, y_train, ALPHAS_TO_TEST, N_SPLITS_CV, RANDOM_STATE)

print("\nCross-Validation Results (Standardized Data):")
print("Alpha | CV Error")
for alpha, err in std_alpha_errors.items():
    print(f"{alpha:<5} | {err:.4f}")

print(f"\nBest alpha (standardized): {best_alpha_std}")

std_model = LogisticRegression(alpha=best_alpha_std, epochs=EPOCHS, lr=LEARNING_RATE, batch_size=BATCH_SIZE)
std_model.fit(X_train_std, y_train)

train_error_std = 1.0 - std_model.score(X_train_std, y_train)
test_error_std = 1.0 - std_model.score(X_test_std, y_test)


print(f"Preprocessing | Best Alpha | Train Error | Test Error")
print(f":------------|-----------:|------------:|-----------:")
print(f"Raw           | {best_alpha_raw:<10} | {train_error_raw:<11.4f} | {test_error_raw:<10.4f}")
print(f"Standardized  | {best_alpha_std:<10} | {train_error_std:<11.4f} | {test_error_std:<10.4f}")


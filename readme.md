<<<<<<< HEAD
# Mini ML Library from Scratch

A lightweight machine learning library implemented **from scratch in Python** without relying on high-level machine learning frameworks such as scikit-learn or PyTorch for model implementations. The project includes classical machine learning algorithms, preprocessing utilities, model selection techniques, and a custom neural network framework with automatic differentiation.
=======
# Mini Machine Learning Library & Autograd Engine

A machine learning framework built entirely from scratch in Python, featuring classical ML algorithms, neural networks, automatic differentiation, optimization algorithms, and model evaluation utilities.

## Key Features

- Reverse-mode automatic differentiation
- Neural network framework
- SGD and Adam optimizers
- Logistic Regression
- Perceptron
- Ridge Regression
- Bayesian Regression
- Gaussian & Bernoulli Naive Bayes
- K-Fold Cross Validation
- Polynomial & Gaussian Feature Transformations
- Fashion-MNIST and Spambase experiments
>>>>>>> c1e3965c54b26bafdfd7f9be376b62740375eaac

This repository was developed as part of a Machine Learning course capstone project and demonstrates the implementation of core ML algorithms from first principles.

<<<<<<< HEAD
---

## Features

### Linear Models

* Logistic Regression
* Least Squares Classifier
* Ridge Regression
* Bayesian Regression
* Perceptron

### Naive Bayes

* Gaussian Naive Bayes
* Bernoulli Naive Bayes

### Neural Networks

* Custom Automatic Differentiation Engine
* Modular Neural Network Layers
* Optimizers
* Loss Functions
* Multi-Layer Perceptron (MLP)

### Preprocessing

* Standard Scaling
* Gaussian Basis Features
* Polynomial Features

### Model Selection

* Train/Test Split
* K-Fold Cross Validation

### Utilities

* Computational Graph Visualization using Graphviz

---

# Project Structure

```text
=======
>>>>>>> c1e3965c54b26bafdfd7f9be376b62740375eaac
Final_BoilerPlate/
│
├── data/
│
├── my_ml_lib/
│   ├── datasets/
│   ├── linear_models/
│   ├── model_selection/
│   ├── naive_bayes/
│   ├── nn/
│   ├── preprocessing/
│   └── visualize.py
│
├── saved_models/
│
├── capstone_showdown.ipynb
├── run_spam_experiment.py
├── create_best_model.py
├── tiny_mlp_graph.py
└── README.md
```

---

# Installation

Clone the repository:

```bash
git clone <repository-url>
cd Final_BoilerPlate
```

Install the required dependency:

```bash
pip install graphviz
```

---

# Running the Spambase Experiment

Run:

```bash
python run_spam_experiment.py
```

This script:

* Loads the Spambase dataset
* Applies Standard Scaling
* Performs 5-Fold Cross Validation
* Tunes the L2 regularization strength
* Evaluates Logistic Regression on raw and standardized features

### Expected Output

| Preprocessing | Best α | Train Error | Test Error |
| ------------- | ------ | ----------: | ---------: |
| Raw           | 0.01   |      0.2491 |     0.2196 |
| Standardized  | 0.01   |      0.0842 |     0.0946 |

---

# Running the Fashion-MNIST Experiments

Launch the notebook:

```bash
jupyter notebook capstone_showdown.ipynb
```

The notebook performs the complete training pipeline:

* Loads Fashion-MNIST
* Splits the dataset into Train, Validation, and Test sets
* Trains multiple classification models
* Tunes hyperparameters
* Plots training loss curves
* Compares model performance
* Saves trained models

Implemented models include:

1. One-vs-Rest Logistic Regression
2. Softmax Regression
3. Softmax Regression with Gaussian Basis Features
4. Multi-Layer Perceptron (MLP)

---

# Best Model

The best-performing model across all experiments was the custom Multi-Layer Perceptron implemented using the project's autograd engine.

### Architecture

```text
784 → 256 → ReLU → 128 → ReLU → 10
```

Validation Accuracy

```text
87.84%
```

Saved model:

```text
saved_models/mlp_256_best_ep10.npz
```

---

# Autograder Interface

The file

```text
create_best_model.py
```

contains the function

```python
def initialize_best_model():
    """
    Returns an untrained instance of the best-performing model
    architecture used during training.
    """
```

The returned architecture matches the saved model weights stored in the `saved_models/` directory.

---

# Reproducibility

To ensure reproducible experiments:

* Fixed random seed (`random_state = 42`)
* Deterministic dataset splitting
* Saved trained model weights
* Consistent evaluation pipeline

---

# Technologies Used

* Python
* NumPy
* Matplotlib
* Graphviz

---

# Future Improvements

* Support for Convolutional Neural Networks (CNNs)
* Additional optimization algorithms
* More activation functions
* Batch Normalization
* Dropout
* Additional datasets
* Model serialization utilities
* Unit tests and documentation

---

# Repository Highlights

* Machine Learning algorithms implemented from scratch
* Custom automatic differentiation engine
* Modular neural network framework
* Cross-validation and hyperparameter tuning
* End-to-end Fashion-MNIST classification pipeline
* Clean and reusable project structure

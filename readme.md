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

Folder structure

Final_BoilerPlate/
│
├── data/                              # Datasets
│
├── my_ml_lib/                         
│   ├── __init__.py
│   │
│   ├── datasets/                     
│   │   ├── __init__.py
│   │   ├── _loaders.py
│   │   └── _synthetic.py
│   │
│   ├── linear_models/                 
│   │   ├── __init__.py
│   │   ├── classification/
│   │   │   ├── __init__.py
│   │   │   ├── logistic.py
│   │   │   ├── least_squares.py
│   │   │   └── perceptron.py
│   │   └── regression/
│   │       ├── __init__.py
│   │       ├── ridge.py
│   │       └── bayes.py
│   │
│   ├── model_selection/               # Data splitting and CV
│   │   ├── __init__.py
│   │   ├── _split.py
│   │   └── _kfold.py
│   │
│   ├── naive_bayes/                   # Naive Bayes models
│   │   ├── __init__.py
│   │   ├── _bnb.py
│   │   └── _gnb.py
│   │
│   ├── nn/                            # Neural network + autograd engine
│   │   ├── __init__.py
│   │   ├── autograd.py
│   │   ├── losses.py
│   │   ├── optim.py
│   │   └── modules/                   # Subdirectory for nn layers
│   │       ├── __init__.py
│   │       ├── base.py
│   │       ├── linear.py
│   │       ├── activations.py
│   │       └── containers.py
│   │
│   ├── preprocessing/                 # Feature transformers
│   │   ├── __init__.py
│   │   ├── _data.py
│   │   ├── _gaussian.py
│   │   └── _polynomial.py
│   │
|── visualize.py                   # Graphviz computation graph helper
│
├── saved_models/                     
│   ├── mlp_256_best_ep10.npz
│   
├── capstone_showdown.ipynb            # Problem 5 - Fashion MNIST
├── run_spam_experiment.py             # Problem 3 - Spambase experiment
├── create_best_model.py               # Autograder entry point
├── README.md                          # Instructions and model info
├── tiny_mlp_graph.py                  




 Install Dependencies

pip install graphviz


If we run:

python run_spam_experiment.py

This will:

 Load the Spambase dataset
 Apply StandardScaler
 Perform 5-Fold Cross-Validation
 Tune the L2 regularization strength
 Output best $\alpha$, train/test errors for raw and standardized features

Expected Output

| Preprocessing | Best α | Train Error | Test Error |
|  ------------ |  ----  |  ---------  | --------   |
| Raw           |  0.01  |    0.2491   |   0.2196   |
| Standardized  |  0.01  |    0.0842   |   0.0946   |


If we run this in Jupyter Notebook:

jupyter notebook capstone_showdown.ipynb


This notebook:

* Loads and splits Fashion-MNIST (train/val/test)
* Trains and tunes the following models:

  1. One-vs-Rest Logistic Regression
  2. Softmax Regression (Raw)
  3. Softmax + Gaussian Basis Features
  4. Multi-Layer Perceptron (MLP)
 Plots loss curves
 Generates a final accuracy comparison table
 Saves trained models under `/saved_models/`



The best model from all experiments was the **MLP** trained using our custom autograd engine.

Architecture:

[784 → 256 → ReLU → 128 → ReLU → 10]


File:

create_best_model.py

Function required by autograder:

python
def initialize_best_model():
    
    Returns an untrained instance of the best model architecture.
    Must match the saved model 'saved_models/best_model.npz'
    


 All random seeds are fixed for reproducibility (`random_state=42`).
 Gaussian feature transformations were memory-intensive and tuned carefully.
 The MLP achieved best generalization (val acc = 0.8784).

# ML ‐ Multi Layer Perceptron ‐ Why

Parent Page - [ML ‐ Multi Layer Perceptron](ML-%E2%80%90-Multi-Layer-Perceptron)

---

## What It Is Used For

Multi Layer Perceptron (MLP) is a small neural network model used for classification or regression when linear models are not flexible enough. It can learn non-linear relationships by stacking hidden layers between inputs and outputs.

In assignments, MLP is typically included to demonstrate how a neural network fits into the same workflow: instantiate → fit → predict → evaluate.

Common assignment use cases:

- Non-linear classification problems
- Comparing neural networks to linear models
- Testing hidden layer configurations
- Scaled numeric feature datasets
- Benchmarking against tree-based models

It is often used to see whether a simple neural network improves performance over baseline classifiers.

---

## When to Use It

Use Multi Layer Perceptron when:

- The relationship between features and target is non-linear
- Features are properly scaled
- You want to test a neural-network-style model
- The dataset is moderate in size
- You are comparing performance across different model families

Avoid it when:

- The dataset is very small (risk of overfitting)
- Features are not scaled
- You need strong interpretability
- Training time must be minimal and deterministic


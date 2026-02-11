# ML ‐ K Nearest Neighbors ‐ Why

Parent Page - [ML ‐ K Nearest Neighbors](ML-%E2%80%90-K-Nearest-Neighbors)

---

## What It Is Used For

K Nearest Neighbors (KNN) predicts a label based on the labels of the closest data points in the training set. It is a distance-based classification (or regression) model that makes decisions by comparing similarity between observations.

In assignments, it is often used to compare instance-based learning with parametric models like Logistic Regression.

Common assignment use cases:

- Simple classification benchmarks
- Comparing distance metrics (Euclidean, Manhattan)
- Testing the impact of scaling
- Small dataset classification problems
- Visual 2D or 3D demonstrations of decision boundaries

It is frequently included to show how model behavior changes when distance and neighborhood size (k) are adjusted.

---

## When to Use It

Use K Nearest Neighbors when:

- The dataset is relatively small
- Features are properly scaled
- You want an intuitive, similarity-based model
- The decision boundary may be non-linear
- You want a quick model with minimal parameter tuning

Avoid it when:

- The dataset is very large (prediction becomes slow)
- Features are not scaled consistently
- There are many irrelevant features
- High dimensionality causes distance metrics to degrade


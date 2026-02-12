# ML ‐ Feature Scaling ‐ Why

Parent Page - [ML ‐ Feature Scaling](ML-%E2%80%90-Feature-Scaling)

---

## What It Is Used For

Feature scaling is the process of normalizing or standardizing numerical features to a common scale, typically by subtracting the mean and dividing by the standard deviation (StandardScaler). This transformation ensures all features contribute equally to distance-based algorithms and gradient descent optimization.

In assignments, feature scaling is critical for demonstrating **deployment realism** — you must use pre-fit scaling parameters (from `scaler.json`) rather than fitting a new scaler on your data. This simulates real-world scenarios where the model and its preprocessing were trained by someone else, and you must apply the exact same transformations.

Common assignment use cases:

- Preparing features for distance-based models (KNN, SVM)
- Improving convergence for gradient-based models (Logistic Regression, MLP)
- Ensuring consistency between training and production data
- Demonstrating preprocessing pipeline reproducibility
- Testing understanding of fit vs. transform

It is **always** used when the assignment provides a `scaler.json` file — this is a non-negotiable requirement, not optional preprocessing.

---

## When to Use It

Use feature scaling when:

- The assignment provides `scaler.json` (mandatory - use those exact parameters)
- Using distance-based models like KNN or SVM (required for correctness)
- Training models with gradient descent (improves convergence)
- Features are on different scales (e.g., age: 20-80, income: 20000-100000)
- Deploying a model that was trained with scaled features

Avoid fitting your own scaler when:

- A pre-fit `scaler.json` is provided (NEVER refit - load and use it!)
- You're evaluating a deployed model on new data (use the original scaler)
- The assignment explicitly says "use the provided scaler parameters"
- You're making predictions on unlabeled data (D.csv) — the scaler was already fit on training data



## What's Inside scaler.json

The file contains the **exact transformation parameters** computed from the original training data:

```json
{
  "feature_names": [
    "wavelet_transformed_variance",
    "wavelet_transformed_skewness",
    "wavelet_transformed_curtosis",
    "image_entropy"
  ],
  "n_features": 4,
  "mean": [0.403, 2.024, 1.290, -1.208],
  "scale": [2.822, 5.777, 4.224, 2.122],
  "var": [7.964, 33.371, 17.846, 4.503],
  "with_mean": true,
  "with_std": true
}
```

**What each field means:**

- `feature_names` - Column names in exact order
- `mean` - Average value for each feature (from training data)
- `scale` - Standard deviation for each feature
- `var` - Variance (scale²) for each feature
- `with_mean` - Whether to center data (subtract mean)
- `with_std` - Whether to scale data (divide by std)

**The transformation formula:**

```
X_scaled = (X - mean) / scale
```

---

## Why This Matters: Deployment Reality

### The Real-World Scenario:

Imagine you work for a bank. They give you:

1. A trained model (already fit)
2. A `scaler.json` file (parameters from training)
3. New banknote data to classify (unlabeled)

**Your job:** Make predictions on the new data.


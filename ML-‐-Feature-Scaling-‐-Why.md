# ML ‐ Feature Scaling ‐ Why

Parent Page - [ML ‐ Assignment 1 Guide](ML-%E2%80%90-Assignment-1-Guide)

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

---

## The Critical Mistake: Overwriting scaler.json

### ❌ Wrong Approach (What NOT to Do):

```python
# WRONG - This overwrites the provided scaler!
scaler = StandardScaler()
scaler.fit_transform(X_train)  # Fits NEW parameters
X_test_scaled = scaler.transform(X_test)

# Save scaler - OVERWRITES the provided one
with open('scaler.json', 'w') as f:
    json.dump(scaler_params, f)
```

**Problem:** You just replaced the instructor's carefully chosen scaling parameters with your own. Now your predictions will be wrong because you're using different transformations than the model expects.

### ✅ Correct Approach (The Right Way):

```python
# CORRECT - Load the provided scaler parameters
import json
import numpy as np

with open('deliverables/scaler.json', 'r') as f:
    scaler_params = json.load(f)

# Extract the parameters
X_mean = np.array(scaler_params['mean'])
X_scale = np.array(scaler_params['scale'])

# Apply scaling manually (or restore a StandardScaler)
X_train_scaled = (X_train - X_mean) / X_scale
X_test_scaled = (X_test - X_mean) / X_scale
D_scaled = (D - X_mean) / X_scale
E_scaled = (E - X_mean) / X_scale

# DO NOT save/overwrite scaler.json - it was provided to you!
```

---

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

**The trap:** If you create a NEW scaler using the new data:

```python
# ❌ DISASTER - New data has different statistics!
new_scaler = StandardScaler()
new_scaler.fit(new_data)  # Mean: [0.5, 3.1, 2.2, -0.9] (different!)
new_scaled = new_scaler.transform(new_data)
prediction = model.predict(new_scaled)  # WRONG - completely nonsense!
```

**Why it's wrong:**
- Training data had mean [0.403, 2.024, ...], new data might have mean [0.5, 3.1, ...]
- The model learned to recognize patterns in the **training scale**, not the new scale
- Your predictions will be garbage because the feature space is transformed differently

**The correct way:**

```python
# ✅ CORRECT - Use the ORIGINAL scaler from training
with open('scaler.json') as f:
    params = json.load(f)

# Apply the SAME transformation that was used during training
scaled_data = (new_data - params['mean']) / params['scale']
prediction = model.predict(scaled_data)  # ✅ Correct!
```

---

## The Assignment Test: Are You Deployment-Ready?

The assignment provides `scaler.json` to test if you understand:

1. **Preprocessing must be consistent** across training and inference
2. **You don't always control the scaler** (someone else trained the model)
3. **Refitting = breaking the model** (different scaling = wrong predictions)
4. **JSON is deployment format** (human-readable, cross-platform)

**If you overwrite scaler.json, you fail the deployment test.** ❌

**If you load and use scaler.json, you pass!** ✅

---

## Alternative: Restoring a StandardScaler Object

If you prefer using sklearn's `scaler.transform()` instead of manual formula:

```python
import json
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load parameters
with open('deliverables/scaler.json', 'r') as f:
    data = json.load(f)

# Create a StandardScaler and restore its state
scaler = StandardScaler(
    with_mean=data["with_mean"],
    with_std=data["with_std"]
)

# Manually set the fitted parameters (DO NOT call fit!)
scaler.mean_ = np.array(data["mean"])
scaler.scale_ = np.array(data["scale"])
scaler.var_ = np.array(data["var"])
scaler.n_features_in_ = data["n_features"]
scaler.feature_names_in_ = np.array(data["feature_names"])

# Now you can use transform() like normal
X_scaled = scaler.transform(X)
```

**Key point:** You're **restoring** a pre-fit scaler, NOT fitting a new one!

---

## Summary: The Golden Rules

1. ✅ **If scaler.json is provided, LOAD it, don't create it**
2. ✅ **Apply the same transformation to ALL data** (train, test, D.csv, E.csv)
3. ✅ **Never call fit() or fit_transform() when scaler.json exists**
4. ✅ **The formula is simple:** `(X - mean) / scale`
5. ❌ **Never overwrite scaler.json** - it's a deliverable, not a working file

**Remember:** In deployment, consistency is everything. Different scaling = broken model! 🎯

---

*Last updated: 2026-02-12*  
*Context: Assignment 1 - Banknote Authentication*

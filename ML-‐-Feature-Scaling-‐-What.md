# ML ‐ Feature Scaling ‐ What

Parent Page - [ML ‐ Feature Scaling](ML-%E2%80%90-Feature-Scaling)

---

## Introduction Videos

### Must Watch: Feature Scaling Explained

**StatQuest: Standardization vs Normalization**
- https://www.youtube.com/watch?v=mnKm3YP56PY
- Clear explanation of StandardScaler and when to use it
- 9 minutes

**Feature Scaling in Machine Learning**
- https://www.youtube.com/watch?v=FDCfw-YqWTE
- Shows why scaling matters for different algorithms
- 8 minutes

---

## What is Feature Scaling?

Feature scaling transforms numerical features so they're on a similar scale. The most common method is **standardization** (StandardScaler), which transforms features to have:

- **Mean = 0** (centered)
- **Standard deviation = 1** (unit variance)

### The Formula

```
X_scaled = (X - mean) / std_dev
```

Where:
- `X` = original feature values
- `mean` = average of the feature (from training data)
- `std_dev` = standard deviation of the feature (from training data)

### Example

Original feature (age): `[20, 30, 40, 50, 60]`
- Mean = 40
- Std = 14.14

Scaled:
```
(20 - 40) / 14.14 = -1.41
(30 - 40) / 14.14 = -0.71
(40 - 40) / 14.14 =  0.00
(50 - 40) / 14.14 =  0.71
(60 - 40) / 14.14 =  1.41
```

Now the feature is centered at 0 with std=1!

---

## Why Features Have Different Scales

Real-world datasets have features with vastly different ranges:

| Feature | Range | Scale |
|---------|-------|-------|
| Age | 20-80 | Tens |
| Income | 20,000 - 200,000 | Thousands |
| Credit Score | 300 - 850 | Hundreds |
| Account Balance | -5,000 - 50,000 | Thousands |

**Problem:** Algorithms like KNN or SVM measure distances. Without scaling:
- Income differences dominate (200,000 vs 20,000 = huge!)
- Age differences become tiny (80 vs 20 = almost nothing!)

**Result:** The model ignores age and only looks at income!

---

## Types of Feature Scaling

### 1. Standardization (StandardScaler) - Most Common

```python
X_scaled = (X - mean) / std_dev
```

- Centers data at 0
- Scales to unit variance
- **Best for:** Most ML algorithms (Logistic Regression, SVM, KNN, MLP)
- **Use when:** Features are roughly normally distributed

### 2. Normalization (MinMaxScaler)

```python
X_scaled = (X - X_min) / (X_max - X_min)
```

- Scales data to [0, 1] range
- **Best for:** Neural networks with bounded activations
- **Use when:** You need features in a specific range

### 3. Robust Scaling (RobustScaler)

```python
X_scaled = (X - median) / IQR
```

- Uses median and interquartile range (IQR)
- **Best for:** Data with outliers
- **Use when:** Outliers are present but legitimate

---

## When Scaling is Required

### Always Required:
- ✅ Distance-based models (KNN, SVM)
- ✅ Models with gradient descent (Logistic Regression, Neural Networks)
- ✅ When provided scaler.json in assignments

### Optional but Recommended:
- ⚠️ Linear Regression (works without, but helps convergence)
- ⚠️ Ensemble methods (Random Forest, XGBoost) - they don't need it but doesn't hurt

### Never Required:
- ❌ Decision Trees (use splits, not distances)
- ❌ Naive Bayes (probabilistic, scale-invariant)

---

## scaler.json: The Assignment Format

In assignments, scaling parameters are saved as JSON:

```json
{
  "feature_names": ["age", "income", "credit_score"],
  "n_features": 3,
  "mean": [45.2, 65000, 680],
  "scale": [15.3, 28000, 95],
  "var": [234.09, 784000000, 9025],
  "with_mean": true,
  "with_std": true
}
```

**What each field means:**
- `mean` - What to subtract from each feature
- `scale` - What to divide by (standard deviation)
- `var` - Variance (scale²)
- `feature_names` - Column order (critical!)

---

## Quick sklearn Example

```python
from sklearn.preprocessing import StandardScaler
import numpy as np

# Training data
X_train = np.array([[20, 30000],
                    [40, 50000],
                    [60, 70000]])

# Fit scaler on training data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

print("Mean:", scaler.mean_)        # [40, 50000]
print("Std:", scaler.scale_)        # [16.33, 16329.93]

# Test data - ONLY transform (don't fit again!)
X_test = np.array([[30, 40000]])
X_test_scaled = scaler.transform(X_test)
```

**Key Rule:** Fit on training data ONCE, then only transform new data!

---

## Common Mistakes

### ❌ Fitting on Test Data

```python
# WRONG - Leaks information!
scaler_test = StandardScaler()
X_test_scaled = scaler_test.fit_transform(X_test)
```

### ❌ Scaling Labels

```python
# WRONG - Never scale the target variable for classification!
scaler.fit_transform(y)  # y is 0/1, don't scale it!
```

### ❌ Refitting When scaler.json Provided

```python
# WRONG - Assignment gives you scaler.json, don't create new one!
scaler = StandardScaler()
scaler.fit(X)  # You just threw away the provided parameters!
```

---

## Summary

✅ **What:** Transform features to mean=0, std=1  
✅ **Why:** Equal contribution, better convergence, required for distance-based models  
✅ **When:** Always for KNN/SVM, usually for gradient descent, never for trees  
✅ **How:** Fit on training data, transform everything else  
✅ **Assignment:** If scaler.json exists, LOAD it, don't create it!  

---

*Last updated: 2026-02-12*  
*Context: ML Preprocessing Fundamentals*

# ML ‐ Feature Scaling ‐ How

Parent Page - [ML ‐ Feature Scaling](ML-%E2%80%90-Feature-Scaling)

---

## Python Implementation Examples

This page shows exactly how to implement feature scaling in various scenarios, with special focus on loading and using `scaler.json` in assignments.

---

## Scenario 1: Training From Scratch (New Project)

When you're starting fresh and training your own models:

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import json

# Load data
df = pd.read_csv('data.csv')
X = df.drop('target', axis=1)
y = df['target']

# Split first (before scaling!)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Fit scaler on training data ONLY
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Save scaler parameters for deployment
scaler_params = {
    "feature_names": X.columns.tolist(),
    "n_features": len(X.columns),
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "var": scaler.var_.tolist(),
    "with_mean": True,
    "with_std": True
}

with open('scaler.json', 'w') as f:
    json.dump(scaler_params, f, indent=2)

print("✅ Scaler saved for deployment!")
```

**Key Points:**
- ✅ Split before scaling
- ✅ Fit ONLY on training data
- ✅ Transform both train and test
- ✅ Save parameters for later use

---

## Scenario 2: Assignment - Load Provided scaler.json (MOST COMMON)

When the assignment gives you `scaler.json`, you MUST load and use it:

### Method A: Manual Scaling (Simplest)

```python
import pandas as pd
import numpy as np
import json

# Load the PROVIDED scaler parameters
with open('deliverables/scaler.json', 'r') as f:
    scaler_params = json.load(f)

# Extract parameters
X_mean = np.array(scaler_params['mean'])
X_scale = np.array(scaler_params['scale'])

print(f"Feature names: {scaler_params['feature_names']}")
print(f"Mean: {X_mean}")
print(f"Scale: {X_scale}")

# Load your data
X_train = pd.read_csv('A.csv', sep=';').drop('target', axis=1)
D = pd.read_csv('D.csv', sep=';')
E = pd.read_csv('E.csv', sep=';').drop('target', axis=1)

# Apply scaling using the formula: (X - mean) / scale
X_train_scaled = (X_train - X_mean) / X_scale
D_scaled = (D - X_mean) / X_scale
E_scaled = (E - X_mean) / X_scale

print("✅ All data scaled using provided parameters!")
```

**Pros:**
- ✅ Simple and explicit
- ✅ No sklearn dependency for scaling
- ✅ Clear what's happening

**Cons:**
- ⚠️ Manual calculation (but it's just one line!)

### Method B: Restore StandardScaler Object

```python
import json
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load parameters
with open('deliverables/scaler.json', 'r') as f:
    data = json.load(f)

# Create StandardScaler and restore its fitted state
scaler = StandardScaler(
    with_mean=data["with_mean"],
    with_std=data["with_std"]
)

# Manually set the learned parameters (DO NOT call fit!)
scaler.mean_ = np.array(data["mean"])
scaler.scale_ = np.array(data["scale"])
scaler.var_ = np.array(data["var"])
scaler.n_features_in_ = data["n_features"]
scaler.feature_names_in_ = np.array(data["feature_names"])

# Now use transform() as normal
X_train_scaled = scaler.transform(X_train)
D_scaled = scaler.transform(D)
E_scaled = scaler.transform(E)

print("✅ StandardScaler restored and applied!")
```

**Pros:**
- ✅ Uses sklearn's transform() method
- ✅ Validates feature count/names automatically

**Cons:**
- ⚠️ More verbose
- ⚠️ Need to set internal attributes (_mean, _scale, etc.)

---

## Scenario 3: Complete Assignment Pipeline

Full example showing data loading, scaling, training, and evaluation:

```python
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score

# ===== 1. Load provided scaler =====
with open('deliverables/scaler.json', 'r') as f:
    scaler_params = json.load(f)

X_mean = np.array(scaler_params['mean'])
X_scale = np.array(scaler_params['scale'])

print(f"Loaded scaler with features: {scaler_params['feature_names']}")

# ===== 2. Load training data =====
df = pd.read_csv('deliverables/A.csv', sep=';')
X = df.drop('counterfeit', axis=1)
y = df['counterfeit']

# ===== 3. Split (before scaling) =====
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# ===== 4. Apply provided scaling =====
X_train_scaled = (X_train - X_mean) / X_scale
X_test_scaled = (X_test - X_mean) / X_scale

print("✅ Training data scaled")

# ===== 5. Train multiple models =====
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'KNN': KNeighborsClassifier(n_neighbors=3),
    'SVM': SVC(gamma='auto')
}

results = {}
for name, model in models.items():
    # Train
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Evaluate
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    
    results[name] = {'accuracy': acc, 'precision': prec, 'recall': rec}
    print(f"\n{name}:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall: {rec:.4f}")

# ===== 6. Predict on D.csv (unlabeled) =====
D = pd.read_csv('deliverables/D.csv', sep=';')
D_scaled = (D - X_mean) / X_scale

print("\n" + "="*60)
print("Predictions on D.csv:")
print("="*60)

for name, model in models.items():
    predictions = model.predict(D_scaled)
    print(f"{name}: {predictions}")

# ===== 7. Evaluate on E.csv (labeled) =====
E_df = pd.read_csv('deliverables/E.csv', sep=';')
E_X = E_df.drop('counterfeit', axis=1)
E_y = E_df['counterfeit']

E_X_scaled = (E_X - X_mean) / X_scale

print("\n" + "="*60)
print("Evaluation on E.csv:")
print("="*60)

for name, model in models.items():
    E_pred = model.predict(E_X_scaled)
    E_acc = accuracy_score(E_y, E_pred)
    print(f"{name}: {E_acc:.4f}")
```

---

## Scenario 4: Saving and Loading with pickle

Alternative to JSON - save the entire scaler object:

```python
import pickle
from sklearn.preprocessing import StandardScaler

# Training: Save scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Later: Load scaler
with open('scaler.pkl', 'rb') as f:
    loaded_scaler = pickle.load(f)

# Use it
X_new_scaled = loaded_scaler.transform(X_new)
```

**Pros:**
- ✅ Simplest - saves entire object
- ✅ One line to save, one to load

**Cons:**
- ❌ Not human-readable
- ❌ Python version dependent
- ❌ Assignments usually require JSON

---

## Common Pitfalls and Fixes

### ❌ Pitfall 1: Fitting New Scaler When You Should Load

```python
# WRONG - Assignment gives you scaler.json!
scaler = StandardScaler()
scaler.fit(X_train)  # ❌ Don't do this!

# RIGHT - Load the provided one
with open('scaler.json') as f:
    params = json.load(f)
X_mean = np.array(params['mean'])
X_scale = np.array(params['scale'])
```

### ❌ Pitfall 2: Overwriting scaler.json

```python
# WRONG - This destroys the provided file!
with open('deliverables/scaler.json', 'w') as f:  # ❌ 'w' mode!
    json.dump(new_params, f)

# RIGHT - Don't save at all if it's provided!
# Just load and use it
```

### ❌ Pitfall 3: Scaling Before Split

```python
# WRONG - Leaks information from test into train!
scaler.fit_transform(X)  # Fit on ALL data
X_train, X_test = train_test_split(X)  # Then split

# RIGHT - Split first, then scale
X_train, X_test = train_test_split(X)
scaler.fit(X_train)  # Only fit on training
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### ❌ Pitfall 4: Scaling Labels

```python
# WRONG - Never scale binary labels!
scaler.fit_transform(y)  # y is [0, 1, 0, 1...] - don't scale!

# RIGHT - Only scale features (X)
X_scaled = scaler.fit_transform(X)
# y stays as-is
```

---

## Quick Reference: The Formula

Remember, StandardScaler is just:

```python
X_scaled = (X - mean) / std_dev
```

That's it! You can always do it manually:

```python
# These are equivalent:
X_scaled = scaler.transform(X)
X_scaled = (X - scaler.mean_) / scaler.scale_
```

---

## Debugging Tips

### Check if Scaling Worked

```python
# After scaling, mean should be ~0, std should be ~1
print("Mean:", X_scaled.mean(axis=0))  # Should be close to [0, 0, 0, ...]
print("Std:", X_scaled.std(axis=0))    # Should be close to [1, 1, 1, ...]
```

### Verify scaler.json Loaded Correctly

```python
with open('scaler.json') as f:
    params = json.load(f)

print("Features:", params['feature_names'])
print("Number of features:", params['n_features'])
print("Mean shape:", len(params['mean']))

# Should match number of columns in your data
assert len(params['mean']) == X.shape[1], "Feature count mismatch!"
```

### Check for NaN After Scaling

```python
import numpy as np

if np.isnan(X_scaled).any():
    print("⚠️ Warning: NaN values after scaling!")
    print("Check for zero std (constant features)")
    print(scaler.scale_)  # If any are 0, you have a constant feature
```

---

## Assignment Checklist

Before you submit:

- [ ] ✅ Loaded `scaler.json` (not created it)
- [ ] ✅ Applied scaling to ALL datasets (train, test, D.csv, E.csv)
- [ ] ✅ Used same scaler for all (not different scalers)
- [ ] ✅ Did NOT scale the target variable (y)
- [ ] ✅ Did NOT overwrite the provided `scaler.json`
- [ ] ✅ Verified feature names match the scaler
- [ ] ✅ Checked for NaN values after scaling

---

*Last updated: 2026-02-12*  
*Context: Assignment 1 - Banknote Authentication*

# ML ‐ Train Test Split ‐ How

Parent Page - [ML ‐ Train Test Split](ML-%E2%80%90-Train-Test-Split)

---

Train-test split is implemented in `sklearn.model_selection.train_test_split`. It divides a dataset into separate training and testing subsets to evaluate model performance on unseen data. The function supports stratified splitting to preserve class distributions and random shuffling for randomization.

---

## Example

```python
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
import numpy as np

# Generate sample data
X, y = make_classification(n_samples=1000, n_features=20, random_state=42)

# Basic split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# Stratified split (preserves class distribution)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Training class distribution: {np.bincount(y_train)}")
print(f"Test class distribution: {np.bincount(y_test)}")

# Three-way split (train/validation/test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
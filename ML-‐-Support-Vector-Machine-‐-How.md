# ML ‐ Support Vector Machine ‐ How

Parent Page - [ML ‐ Support Vector Machine](ML-%E2%80%90-Support-Vector-Machine)

---

Support Vector Machine is implemented in `sklearn.svm.SVC`. It finds the optimal hyperplane that maximizes the margin between classes. Kernel functions allow the model to handle non-linear decision boundaries.

---

## Example

```python
from sklearn.svm import SVC
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

model = SVC(gamma='auto')

# Generate sample data
X, y = make_classification(n_samples=100, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = SVC(gamma='auto')
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
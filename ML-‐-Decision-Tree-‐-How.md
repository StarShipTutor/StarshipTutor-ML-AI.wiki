# ML ‐ Decision Tree ‐ How

Parent Page - [ML ‐ Decision Tree](ML-%E2%80%90-Decision-Tree)

---

Decision Tree is implemented in `sklearn.tree.DecisionTreeClassifier`. It creates a tree structure of decision rules by recursively splitting data based on feature thresholds. Each leaf node represents a class label.

---

## Example

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

model = DecisionTreeClassifier(random_state=42)

# Generate sample data
X, y = make_classification(n_samples=100, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

---

## **2. K-Nearest Neighbors - How**

```markdown
# ML ‐ K Nearest Neighbors ‐ How

Parent Page - [ML ‐ K Nearest Neighbors](ML-%E2%80%90-K-Nearest-Neighbors)

---

K-Nearest Neighbors is implemented in `sklearn.neighbors.KNeighborsClassifier`. It classifies data points based on the majority vote of their k nearest neighbors in the feature space. Distance metrics like Euclidean or Manhattan determine proximity.

---

## Example

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

model = KNeighborsClassifier(n_neighbors=5)

# Generate sample data
X, y = make_classification(n_samples=100, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
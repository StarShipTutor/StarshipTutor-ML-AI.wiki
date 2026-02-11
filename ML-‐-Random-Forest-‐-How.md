# ML ‐ Random Forest ‐ How

Parent Page - [ML ‐ Random Forest](ML-%E2%80%90-Random-Forest)

---

Random Forest is implemented in `sklearn.ensemble.RandomForestClassifier`. It builds multiple decision trees on random subsets of data and features, then combines their predictions through voting. This reduces overfitting and improves stability.

---

## Example

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

model = RandomForestClassifier(n_estimators=100, random_state=42)

# Generate sample data
X, y = make_classification(n_samples=100, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
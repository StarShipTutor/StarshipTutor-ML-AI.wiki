# ML ‐ XGBoost ‐ How

Parent Page - [ML ‐ XGBoost](ML-%E2%80%90-XGBoost)

---

XGBoost is implemented in `xgboost.XGBClassifier`. It uses gradient boosting to build an ensemble of decision trees sequentially, where each tree corrects errors from previous trees. This produces highly accurate models for structured data.

---

## Example

```python
from xgboost import XGBClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

model = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')

# Generate sample data
X, y = make_classification(n_samples=100, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
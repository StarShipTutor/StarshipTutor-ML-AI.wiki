# ML ‐ Logistic Regression ‐ How

Parent Page - [ML ‐ Logistic Regression](ML-%E2%80%90-Logistic-Regression)

---

Logistic Regression is implemented in `sklearn.linear_model.LogisticRegression`. It predicts binary class probabilities by fitting a logistic function to the data. The model outputs probabilities between 0 and 1, with a default threshold of 0.5 for classification.

---

## Example

```python
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

model = LogisticRegression(solver='liblinear')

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
print(classification_report(y_test, y_pred))
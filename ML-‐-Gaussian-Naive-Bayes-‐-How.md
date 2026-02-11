# ML ‐ Gaussian Naive Bayes ‐ How

Parent Page - [ML ‐ Gaussian Naive Bayes](ML-%E2%80%90-Gaussian-Naive-Bayes)

---

Gaussian Naive Bayes is implemented in `sklearn.naive_bayes.GaussianNB`. It applies Bayes' theorem with the assumption that features are independent and follow a Gaussian distribution. The model calculates class probabilities based on these distributions.

---

## Example

```python
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

model = GaussianNB()

# Generate sample data
X, y = make_classification(n_samples=100, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = GaussianNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
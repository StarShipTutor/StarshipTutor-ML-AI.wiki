# ML ‐ Linear Regression ‐ How

Parent Page - [ML ‐ Linear Regression](ML-%E2%80%90-Linear-Regression)

---

Linear Regression is implemented in `sklearn.linear_model.LinearRegression`. It predicts continuous numeric values by fitting a linear equation to observed data. The model finds coefficients that minimize the sum of squared residuals between predictions and actual values.

---

## Setup

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()


from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Generate sample data
X, y = make_regression(n_samples=100, n_features=10, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE: {mse:.2f}")
print(f"R²: {r2:.2f}")
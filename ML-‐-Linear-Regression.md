# Linear Regression

---

## Model Name

Linear Regression

---

## What It Is Used For

Linear Regression is used to predict a **continuous numerical value**.

Common assignment use cases:

- Predicting prices
- Predicting scores
- Forecasting quantities
- Modeling relationships between numeric variables

It is often used as a **baseline regression model** before trying more complex methods.

---

## When to Use It

Use Linear Regression when:

- The target variable is numeric
- You want a simple, interpretable model
- You need a baseline comparison
- The relationship appears roughly linear

Avoid it when:

- The target is categorical (use classification models)
- The data is strongly non-linear without feature engineering

---

## Python Package

Primary implementation:

- `sklearn.linear_model.LinearRegression`

Optional (if statistical output required):

- `statsmodels.api.OLS`

---

## Basic Assignment Workflow

### 1. Instantiate

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

# Linear Regression

---

## Model Name

Linear Regression

---

## Description

Linear Regression is a supervised learning algorithm used for predicting continuous numerical outcomes.

It models the relationship between input features and a target variable by fitting a linear equation to observed data. The core assumption is that the target can be approximated as a weighted sum of the input variables.

It is commonly used for forecasting, trend analysis, and baseline regression modeling.

---

## Python Packages

Primary implementation:

- scikit-learn: `sklearn.linear_model.LinearRegression`

Alternative statistical implementation:

- statsmodels: `statsmodels.api.OLS`

Supporting packages:

- numpy
- pandas

---

## Intro Videos

1. StatQuest – Linear Regression Clearly Explained
2. 3Blue1Brown – Linear Algebra and Least Squares
3. Andrew Ng – Linear Regression (Machine Learning Course)

(Select 1–3 concise introductory videos.)

---

## Example Code

### Typical Data Application

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

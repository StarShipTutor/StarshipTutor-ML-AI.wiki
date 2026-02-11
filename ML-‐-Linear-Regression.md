# Model Name - Linear Regression

---

## Description - What It Is Used For
...

---
- What ( Intro Videos ) - [Page](ML-%E2%80%90-Linear-Regression-%E2%80%90-What)
- Why ( Theory ) - [Page](ML-%E2%80%90-Linear-Regression-%E2%80%90-Why)
- How ( Python Examples ) - [Page](ML-%E2%80%90-Linear-Regression-%E2%80%90-How)
- AI First ( Prompt & Skills ) - [Page](ML-%E2%80%90-Linear-Regression-%E2%80%90-AI-First)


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

## Intro Videos

Linear Regression, Clearly Explained!!! - [Video](https://www.youtube.com/watch?v=7ArmBVF2dCs&t=138s)

Machine Learning in Python: Building a Linear Regression Model - [Video](https://www.youtube.com/watch?v=R15LjD8aCzc&t=51s)

## Advanced Videos

Linear Regression Summary in R - [Video](https://www.youtube.com/watch?v=7WPfuHLCn_k)

Linear Regression Plots in R - [Video](https://www.youtube.com/watch?v=rfH7pCFvFT0&t=3s)

---

## Python Package

Primary implementation:

- `sklearn.linear_model.LinearRegression`

Optional (if statistical output required):

- `statsmodels.api.OLS`

---

## Basic Workflow

### 1. Instantiate

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

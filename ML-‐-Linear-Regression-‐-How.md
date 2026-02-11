# ML ‐ Linear Regression ‐ How

Parent Page - [ML ‐ Linear Regression](ML-%E2%80%90-Linear-Regression)

---

Linear Regression is implemented in `sklearn.linear_model.LinearRegression`. It predicts continuous numeric values by fitting a linear equation to observed data. The model finds coefficients that minimize the sum of squared residuals between predictions and actual values.

---

## Setup

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
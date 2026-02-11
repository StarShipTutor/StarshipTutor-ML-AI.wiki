# ML ‐ Logistic Regression ‐ Why

Parent Page - [ML ‐ Logistic Regression](ML-%E2%80%90-Logistic-Regression)

---

## What It Is Used For

Logistic Regression is used to predict the probability of a binary outcome. Instead of predicting a number like Linear Regression, it predicts class membership (0 or 1). In assignments, it is typically the first classification model implemented and serves as a stable baseline before testing more complex classifiers.

Common assignment use cases:

- Fraud detection (fraud / not fraud)
- Spam classification
- Pass / fail prediction
- Medical test result (positive / negative)
- Counterfeit detection

It is often used as the baseline classification model before moving to tree-based or ensemble methods.

---

## When to Use It

Use Logistic Regression when:

- The target variable is binary
- You need a fast, reliable baseline classifier
- Interpretability matters
- Features are numeric and reasonably scaled
- You want probability outputs (`predict_proba`)

Avoid it when:

- The relationship between features and target is highly non-linear
- The dataset is extremely large and tree ensembles may scale better
- The target has complex multi-class structure without proper configuration

# ML ‐ Random Forest ‐ Why

Parent Page - [ML ‐ Random Forest](ML-%E2%80%90-Random-Forest)

---

## What It Is Used For

Random Forest is an ensemble model that combines multiple Decision Trees to improve stability and reduce overfitting. Instead of relying on a single tree, it averages the predictions of many trees built on random subsets of the data.

In assignments, Random Forest is commonly used as a strong default model that often performs well without extensive tuning.

Common assignment use cases:

- Binary or multi-class classification
- Improving performance over a single Decision Tree
- Comparing ensemble vs. single-model approaches
- Feature importance analysis
- Structured tabular datasets

It is frequently used as a reliable benchmark model because it balances accuracy and ease of use.

---

## When to Use It

Use Random Forest when:

- You want better performance than a single Decision Tree
- The relationship between features and target is non-linear
- You want a model that handles mixed feature types well
- Minimal preprocessing is desired
- You need feature importance measures

Avoid it when:

- Model interpretability must be extremely simple
- Training time must be minimal
- The dataset is extremely large and memory is limited
- You need fine-grained probability calibration


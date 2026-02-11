# ML ‐ Train Test Split ‐ Why

Parent Page - [ML ‐ Train Test Split](ML-%E2%80%90-Train-Test-Split)

---

## What It Is Used For

Train-test split is used to evaluate machine learning model performance on unseen data by dividing the dataset into separate training and testing subsets. It helps detect overfitting and ensures models generalize beyond the training data.

In assignments, train-test split is a fundamental technique introduced early to establish proper evaluation methodology before model selection and tuning.

Common assignment use cases:

- Evaluating model generalization
- Preventing overfitting detection
- Creating holdout validation sets
- Establishing baseline performance
- Comparing multiple models fairly

It is frequently used as the standard evaluation approach to separate model training from performance testing.

---

## When to Use It

Use train-test split when:

- You need to evaluate model performance on unseen data
- The dataset is large enough to split (typically 100+ samples)
- You want to detect overfitting
- You need a simple, single evaluation metric
- The data is independent and identically distributed (i.i.d.)

Avoid it when:

- The dataset is too small (use cross-validation instead)
- Time-series data requires chronological splits
- Classes are severely imbalanced (use stratified split)
- You need more robust performance estimates (use k-fold cross-validation)
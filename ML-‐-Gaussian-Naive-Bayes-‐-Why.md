# ML ‐ Gaussian Naive Bayes ‐ Why

Parent Page - [ML ‐ Gaussian Naive Bayes](ML-%E2%80%90-Gaussian-Naive-Bayes)

---

## What It Is Used For

Gaussian Naive Bayes is a probabilistic classifier based on Bayes' theorem with an independence assumption between features. It assumes that features follow a Gaussian (normal) distribution and calculates class probabilities based on these distributions.

In assignments, Gaussian Naive Bayes is often included as a fast, simple baseline classifier that demonstrates probabilistic thinking before moving to more complex models.

Common assignment use cases:

- Binary classification with continuous features
- Baseline probabilistic classifier
- Comparing probabilistic vs. margin-based classifiers
- Small to medium-sized datasets
- Quick classification benchmarks

It is frequently used to show how assumptions about data distribution affect model performance.

---

## When to Use It

Use Gaussian Naive Bayes when:

- Features are roughly normally distributed
- You need a very fast training and prediction model
- The dataset is small to medium-sized
- Independence assumption is reasonable
- You want a probabilistic baseline model

Avoid it when:

- Features have strong dependencies
- Features are not normally distributed
- The independence assumption is clearly violated
- You need the highest possible accuracy
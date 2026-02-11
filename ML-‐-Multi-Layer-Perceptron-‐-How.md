# ML ‐ Multi Layer Perceptron ‐ How

Parent Page - [ML ‐ Multi Layer Perceptron](ML-%E2%80%90-Multi-Layer-Perceptron)

---

Multi-Layer Perceptron is implemented in `sklearn.neural_network.MLPClassifier`. It uses a feedforward neural network with one or more hidden layers to learn non-linear patterns. Backpropagation optimizes weights during training.

---

## Example

```python
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

model = MLPClassifier(hidden_layer_sizes=(10, 5), max_iter=1000, random_state=42)

# Generate sample data
X, y = make_classification(n_samples=100, n_features=20, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = MLPClassifier(hidden_layer_sizes=(10, 5), max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
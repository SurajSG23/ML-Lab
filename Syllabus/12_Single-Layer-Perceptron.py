import numpy as np
from sklearn.linear_model import Perceptron

# Input and Output for AND gate
X_and = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
Y_and = np.array([0, 0, 0, 1])

# Input and Output for OR gate
X_or = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])
Y_or = np.array([0, 1, 1, 1])

# Create and train Perceptron for AND gate
perceptron_and = Perceptron()
perceptron_and.fit(X_and, Y_and)

# Create and train Perceptron for OR gate
perceptron_or = Perceptron()
perceptron_or.fit(X_or, Y_or)

# Predictions for AND gate
print("AND function predictions:")
print(perceptron_and.predict(X_and))

# Predictions for OR gate
print("\nOR function predictions:")
print(perceptron_or.predict(X_or))

# Testing single input for AND
and_test_input = np.array([[1, 0]])
print("\nAND function prediction for input [1,0]:")
print(perceptron_and.predict(and_test_input))

# Testing single input for OR
or_test_input = np.array([[1, 0]])
print("\nOR function prediction for input [1,0]:")
print(perceptron_or.predict(or_test_input))

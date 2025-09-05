import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Load dataset
iris = load_iris()
X = iris.data

# K-means with 3 clusters
classifier = KMeans(n_clusters=3, random_state=0)
classifier.fit(X)
labels = classifier.labels_

print("Cluster Labels:", labels)

# Plotting (first two features)
x = X[:, 0]  # Sepal Length
y = X[:, 1]  # Sepal Width

plt.scatter(x, y)
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.title('K-means Clustering (Iris Dataset)')
plt.show()

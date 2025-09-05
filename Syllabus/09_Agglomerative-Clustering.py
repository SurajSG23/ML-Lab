import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.datasets import load_iris

# Load the Iris dataset (first 6 data points)
iris = load_iris()
data = iris.data[:6]

# Function to calculate proximity matrix
n = 6
proximity_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        proximity_matrix[i, j] = np.linalg.norm(data[i] - data[j])
        proximity_matrix[j, i] = proximity_matrix[i, j]

print("Proximity matrix:")
print(proximity_matrix)

# Function to plot dendrogram - single linkage
linkage_matrix = linkage(data, method='single')
dendrogram(linkage_matrix)
plt.title('Dendrogram - SINGLE Linkage')
plt.xlabel('Data Points')
plt.ylabel('Distance')
plt.show()

# Function to plot dendrogram - complete linkage
linkage_matrix = linkage(data, method='complete')
dendrogram(linkage_matrix)
plt.title('Dendrogram - COMPLETE Linkage')
plt.xlabel('Data Points')
plt.ylabel('Distance')
plt.show()

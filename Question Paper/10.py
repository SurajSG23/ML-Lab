# Principal Component Analysis
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

# Load dataset
x = load_iris().data

# Apply PCA
pca = PCA(n_components=2)
X_projected = pca.fit_transform(x)

# Plotting
pc1 = X_projected[:, 0]
pc2 = X_projected[:, 1]

plt.scatter(pc1, pc2)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA of Iris Dataset")
plt.show()

# Linear Discriminant Analysis
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# Load dataset
X = load_iris().data
y = load_iris().target

# Apply LDA
lda = LinearDiscriminantAnalysis(n_components=2)
X_projected = lda.fit_transform(X, y)

# Extract linear discriminants
ld1 = X_projected[:, 0]
ld2 = X_projected[:, 1]

# Plotting
plt.scatter(ld1, ld2)
plt.xlabel("Linear Discriminant 1")
plt.ylabel("Linear Discriminant 2")
plt.title("LDA of Iris Dataset")
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn import datasets

np.random.seed(42)
# mean 0,0 means that they are both centered at the origin
mean=[0,0]
# covariancematrix shows X1 has a variance of 3 and X2 has a variance of 2....the 2 off-digonals mean X1 and X2 are positively correlated ...when X1 is large,X2 tends rto be large as well
cov=[[3,2],[2,2]]
X=np.random.multivariate_normal(mean=mean,cov=cov,size=200)

# visualize the ralationship between the two features x1 and x2
# Scatter plot of the two features
plt.figure()
plt.scatter(X[:, 0], X[:, 1],  edgecolor='k', alpha=0.7)
plt.title("Scatter Plot of Bivariate Normal Distribution")
plt.xlabel("X1")
plt.ylabel("X2")
plt.axis('equal')
plt.grid(True)
plt.show()

# perform PCA on the dataset
pca=PCA(n_components=2)
X_pca=pca.fit_transform(X)

# Get the principal components from the model
components=pca.components_
print(pca.explained_variance_ratio_)

# Project the data onto its principal component axes¶
# The projection of the data onto a given principal component yields the coordinates of each of the data points along that component's direction.

projection_pc1=np.dot(X,components[0])
projection_pc2=np.dot(X,components[1])

# projection_pc1is a 1D matrix....so multiply to convert it back to 2D coordinates for plotting
x_pc1=projection_pc1*components[0][0]
y_pc1=projection_pc1*components[0][1]
x_pc2=projection_pc2*components[1][0]
y_pc2=projection_pc2*components[1][1]


# plot the original data and the projections onto the principal components
plt.figure()
plt.scatter(X[:, 0], X[:, 1], label='Original Data', ec='k', s=50, alpha=0.6)

# Plot the projections along PC1 and PC2
plt.scatter(x_pc1, y_pc1, c='r', ec='k', marker='X', s=70, alpha=0.5, label='Projection onto PC 1')
plt.scatter(x_pc2, y_pc2, c='b', ec='k', marker='X', s=70, alpha=0.5, label='Projection onto PC 2')
plt.title('Linearly Correlated Data Projected onto Principal Components', )
plt.xlabel('Feature 1',)
plt.ylabel('Feature 2',)
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()
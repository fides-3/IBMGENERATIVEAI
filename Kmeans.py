# CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING
# Importing the libraries
import numpy as np;
import matplotlib.pyplot as plt;
import pandas as pd;
from sklearn.cluster import KMeans;
from sklearn.datasets import make_blobs;
import seaborn as sns;
from sklearn.preprocessing import StandardScaler;
import plotly.express as px;
import warnings
warnings.filterwarnings('ignore')


# Input

# n_samples: The total number of points equally divided among clusters.
# Value will be: 5000
# centres : The number of centres to generate, or the fixed centre locations.
# Value will be: [[4, 4], [-2, -1], [2, -3],[1,1]]
# cluster_std: The standard deviation of the clusters.
# Value will be: 0.9

# Output
# X: Array of shape [n_samples, n_features]. (Feature Matrix)
# The generated samples.
# y: Array of shape [n_samples]. (Response Vector)
# The integer labels for cluster membership of each sample.

# use make_blobs to create the clusters
X,y=make_blobs(n_samples=5000,centers=[[4,4],[-2,-1],[2,-3],[1,1]],cluster_std=0.9)

# scatter plot
# first x..plots all rows and first column in x axis and then all rows and second column in y axis
# ec edge color=black s=80 marker size of 80 points alpha is for transparency
plt.scatter(X[:,0],X[:,1],marker='.',ec='k',alpha=0.3,s=80)
# plt.show()

# SETTING UP KMEANS
# init: Initialization method of the centroids.
# Value will be: k-means++
# k-means++: Selects initial cluster centres for k-means clustering in a smart way to speed up convergence.
# n_clusters: The number of clusters to form as well as the number of centroids to generate.
# Value will be: 4 (since we have 4 centres)
# n_init: Number of times the k-means algorithm will be run with different centroid seeds. The final results will be the best output of n_init consecutive runs in terms of inertia.
# Value will be: 12

k_means=KMeans(init='k-means++',n_clusters=4,n_init=12)

# fit the model
k_means.fit(X)

# Each value is an integer (0, 1, 2, ...) indicating which cluster that data point was assigned to. The array length matches the number of samples in your dataset.
# The trailing underscore (_) is a scikit-learn convention — it means the attribute is only available after calling .fit() 
# get the label for each point
k_means_labels=k_means.labels_

# We will also get the coordinates of the cluster centers using k_means.cluster_centers_
k_means_cluster_centers=k_means.cluster_centers_

# creating the visual plot
fig=plt.figure(figsize=(6,4))

# plt.cm.tab10(...) — samples colors from the Tab10 colormap at those positions
# len(...) — counts how many clusters eg 4
# np.linspace(0, 1, 4) — creates evenly spaced values between 0 and 1 
# set(k_means_labels) — gets the unique cluster labels (e.g., {0, 1, 2})
colors=plt.cm.tab10(np.linspace(0,1,len(set(k_means_labels))))

# create a plot
# 1 row,1 column and this is the first plot on the left
ax=fig.add_subplot(1,1,1)

#  For loop that plots the data points and centroids.
# k will range from 0-3, which will match the possible clusters that each
# data point is in.
for k,col in zip (range(len(k_means_cluster_centers)),colors):

# Create a list of all data points, where the data points that are 
# in the cluster (ex. cluster 0) are labeled as true, else they are
# labeled as false.
 my_members=(k_means_labels==k  )

# define the centroid for the cluster
cluster_center=k_means_cluster_centers[k]

# plot the data points that are in the cluster
ax.plot(X[my_members, 0], X[my_members, 1], 'w', markerfacecolor=col, marker='.',ms=10)

# Plots the centroids with specified color, but with a darker outline
# cluster_center[0] is the x coordinate of the centroid and cluster_center[1] is the y coordinate of the centroid. The marker is a circle ('o'), the face color is set to the current cluster color (col), the edge color is black ('k'), and the marker size is 16 points.
ax.plot(cluster_center[0], cluster_center[1], 'o', markerfacecolor=col,  markeredgecolor='k', markersize=6)

ax.set_title('KMeans')
# removing the ticks on the x and y axes for a cleaner look...there is nothing on the axes ..no numbers
ax.set_xticks(())
ax.set_yticks(())
plt.show()
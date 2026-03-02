import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# load the dataset
cust_df=pd.read_csv("https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%204/data/Cust_Segmentation.csv")
# print(cust_df.head(5))

# address is a categorica variable and its not useful in clustering because of the eucladian distance metric used in kmeans so we drop it
cust_df=cust_df.drop("Address",axis=1)

# Drop NaNs-not a number from the dataframe
cust_df=cust_df.dropna()
# print(cust_df.info())

# normalize the data
# this leaves out the first column which is the customer id and is not useful in clustering
X=cust_df.values[:,1:]

Clus_dataset=StandardScaler().fit_transform(X)

k_means=KMeans(init="k-means++",n_clusters=3,n_init=12)
k_means.fit(X)
labels=k_means.labels_
# print(labels)


# We assign the k-means cluster labels to each row in the dataframe.
cust_df["Clus_km"] = labels

# We can easily check the centroid values by averaging the features in each cluster. These values indicate the central point of the cluster from the vantage point of the field in question.
# print(cust_df.groupby("Clus_km").mean())
area = np.pi * ( X[:, 1])**2  
plt.scatter(X[:, 0], X[:, 3],s=area ,c=labels.astype(float), cmap='tab10', ec='k',alpha=0.5)
plt.xlabel('Age', fontsize=18)
plt.ylabel('Income', fontsize=16)
plt.title('Customer Segmentation using K-means Clustering', fontsize=20)
plt.show()
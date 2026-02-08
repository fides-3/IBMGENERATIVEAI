import numpy as np;
import pandas as pd;
import matplotlib.pyplot as plt;
from sklearn.model_selection import train_test_split;
from sklearn.metrics import r2_score,mean_squared_error;
from sklearn.ensemble import RandomForestRegressor;
from sklearn.datasets import fetch_california_housing;
from xgboost import XGBRegressor;
import time;

# In this lab, you'll create and measure the relative performances of Random Forest and XGBoost regression models for predicting house prices using the California Housing Dataset. 'Performance' means both speed and accuracy.

# load the dataset
df=pd.read_csv("https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/UZPRFNucrENAFm25csq6eQ/California-housing.csv")

# print(df.head())
# separate input and target
X=df.drop('Target',axis=1)
y=df["Target"]

# split data into training and test sets
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# features and observations the dataset has
N_observations,N_features=X.shape
print("Number of observations:",N_observations)
print("Number of features:",N_features)


# initializing the models with 100 trees and a random state of 42 for reproducibility. The n_estimators parameter specifies the number of trees in the ensemble, while random_state ensures that the results are consistent across different runs.
n_estimators=100
rf = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
xgb = XGBRegressor(n_estimators=n_estimators, random_state=42)

# look for time taken to train the models
# Random Forest
start_time_rf=time.time()
rf.fit(X_train,y_train)
end_time_rf=time.time()
rf_train_time=end_time_rf - start_time_rf

# XGBoost
start_time_xgb=time.time()
xgb.fit(X_train,y_train)
end_time_xgb=time.time()
xgb_train_time=end_time_xgb - start_time_xgb        

# look for time taken to predict the test set
# Random Forest
start_time_rf=time.time()
y_pred_rf=rf.predict(X_test)
end_time_rf=time.time()
rf_pred_time=end_time_rf - start_time_rf

# XGBoost
start_time_xgb=time.time()
y_pred_xgb=xgb.predict(X_test)
end_time_xgb=time.time()
xgb_pred_time=end_time_xgb - start_time_xgb

# calculate R^2 and MSE foer bith models
# Random Forest
mse_rf=mean_squared_error(y_test,y_pred_rf)
r2_rf=r2_score(y_test,y_pred_rf)

# XGBoost
mse_xgb=mean_squared_error(y_test,y_pred_xgb)
r2_xgb=r2_score(y_test,y_pred_xgb)

print(f'Random Forest:  MSE = {mse_rf:.4f}, R^2 = {r2_rf:.4f}')
print(f'XGBoost:  MSE = {mse_xgb:.4f}, R^2 = {r2_xgb:.4f}')

# print the timings
print(f'Random Forest:  Training Time = {rf_train_time:.3f} seconds, Testing time = {rf_pred_time:.3f} seconds')
print(f'XGBoost:  Training Time = {xgb_train_time:.3f} seconds, Testing time = {xgb_pred_time:.3f} seconds')

# standard deviation of y test
std_y=np.std(y_test)

# visualize the results
# width 14 height 6
plt.figure(figsize=(14, 6))

# Random Forest plot
# 1 row 2 columns and first plot on the left
plt.subplot(1, 2, 1)
# y etst contain actual values and this is in x axis and y_pred_rf contains predicted values and this is in y axis alpha is for transparency and color is blue and ec is  edge color for the points k is black
plt.scatter(y_test, y_pred_rf, alpha=0.5, color="blue",ec='k')
# plot a dashed line representing a perfect model where predicted values equal actual values. The line is black ('k--') and has a linewidth of 2 (lw=2). This serves as a reference to visually assess how closely the predictions match the actual values. this line drawa y=x line .min and max show the minimum and maximum value of the axis
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2,label="perfect model")

# this plots the same line but upwards since std is added
plt.plot([y_test.min(), y_test.max()], [y_test.min() + std_y, y_test.max() + std_y], 'r--', lw=1, label="+/-1 Std Dev")

# this plots the same line but below since std is subtracted
plt.plot([y_test.min(), y_test.max()], [y_test.min() - std_y, y_test.max() - std_y], 'r--', lw=1, )

# set limits for x and y axes to be between 0 and 6 to focus on the range of values where most of the data points lie. This helps in better visualization of the predictions and their deviations from the actual values.
plt.ylim(0,6)
plt.title("Random Forest Predictions vs Actual")
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.legend()

# XGBoost plot
# Everything is same as above but color is orange and title is changed to XGBoost
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred_xgb, alpha=0.5, color="orange",ec='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2,label="perfect model")
plt.plot([y_test.min(), y_test.max()], [y_test.min() + std_y, y_test.max() + std_y], 'r--', lw=1, label="+/-1 Std Dev")
plt.plot([y_test.min(), y_test.max()], [y_test.min() - std_y, y_test.max() - std_y], 'r--', lw=1, )
plt.ylim(0,6)
plt.title("XGBoost Predictions vs Actual")
plt.xlabel("Actual Values")
plt.legend()
plt.tight_layout()
plt.show()



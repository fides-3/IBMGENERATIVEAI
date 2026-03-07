import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error,root_mean_squared_error,r2_score,mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import skew
from sklearn.datasets import fetch_california_housing

# load the dataset
data=fetch_california_housing()
X,y=data.data,data.target

# Print the description of the California Housing data set
# print(data.DESCR)

# split the data into training and test sets
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# explore the trainig data
# this converts the training data into a pandas dataframe for easier exploration and visualization. The columns of the dataframe are named according to the feature names provided in the dataset, and an additional column 'MedHouseVal' is added to represent the target variable (house values).
eda=pd.DataFrame(data=X_train)
eda.columns=data.feature_names
eda['MedHouseVal']=y_train
# print(eda.describe())


# how are the median house values distributed?
plt.hist(1e5*y_train,bins=30,color='blue',edgecolor='black')
plt.title(f'Median house value distribution \nSkewness:{skew(y_train):.2f}')
plt.xlabel('Median house value')
plt.ylabel('Frequency')
plt.show()

# initializing random forest model
rf_regressor=RandomForestRegressor(n_estimators=100,random_state=42)
rf_regressor.fit(X_train,y_train)

# predict on test set
y_pred_test=rf_regressor.predict(X_test)

# evaluate the model performance using various metrics
mae = mean_absolute_error(y_test, y_pred_test)
mse = mean_squared_error(y_test, y_pred_test)
rmse = root_mean_squared_error(y_test, y_pred_test)
r2 = r2_score(y_test, y_pred_test)
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score: {r2:.4f}")

plt.scatter(y_test, y_pred_test, alpha=0.5, color="blue")
# this draws a y=x line 
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Random Forest Regression - Actual vs Predicted")
plt.show()

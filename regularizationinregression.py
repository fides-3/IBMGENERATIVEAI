import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import explained_variance_score,mean_absolute_error,mean_squared_error,r2_score
from sklearn.linear_model import LinearRegression,Ridge,Lasso


# define a function to display evaluation metrics
def regression_results(y_true,y_pred,regr_type):
    ev=explained_variance_score(y_true,y_pred)
    mae=mean_absolute_error(y_true,y_pred)
    mse=mean_squared_error(y_true,y_pred)
    r2=r2_score(y_true,y_pred)

    print('Evaluation metrics for '+ regr_type  +' Linear Regression')
    print('Explained_variance:',round(ev,4))
    print('Mean Absolute Error:',round(mae,4))
    print('Mean Squared Error:',round(mse,4))           
    print('R2 Score:',round(r2,4))
    print('RMSE:',round(np.sqrt(mse),4))

  
#   Generate a simple dataset with one feature
# We'll create a simple data set with a linear relationship between the target and a single feature. We'll add some noise to the target to simulate real data. We'll also create a data set from this one that has outliers added. Then you'll compare the three linear regression model performances on the two datasets, with and without sigiifcant outliers added.
noise=1
np.random.seed(42)

# np.random.rand generates 1000 numbers between 0 and 1, by multiplying by 2 we get numbers between 0 and 2.
X=2*np.random.rand(1000,1)

# we create a target variable y that has a linear relationship with X, plus some random noise. The true relationship is y = 4 + 3*X + noise, where the noise is normally distributed with mean 0 and standard deviation 1. This means that for each value of X, the corresponding value of y will be around 4 + 3*X, but it will vary due to the added noise. 4 is the intercept and 3 is the slope of the straight line.Noise andds some messiness to simulate real world data
y=4+3*X+np.random.randn(1000,1)

# This is same formula but without noise..it is a perfect straight line
y_ideal=4+3*X

# Adding outliers to the data

# y.reshape changes a 2D array to a 1D list,y has 1000 rows and 1 column and it changes to 1000 values in a row
# .copy enables us to modify the y_outlier variable without affecting the original y variable. This is important because we want to keep the original data intact for comparison purposes, while we can freely modify y_outlier to add outliers without worrying about altering the original target values in y.
y_outlier=pd.Series(y.reshape(-1).copy())

# Identify indices where the feature variable X is greater than a certain threshold
# .flatten converts X from a 2D array to a list.Looks if a certain number in X is greater than 1.5 and returns True or false. np.where returns indices where true occurred as a tuple.We use [0] to get the first item in this tuple which is an arrar of indices thet satisfied the condition
threshold=1.5
outlier_indices=np.where(X.flatten()>threshold)[0]

# number of outliers to add
num_outliers=5

# fromt the outlier indices randomly select 5 indices. replace=false means do not select the same index twice
selected_indices=np.random.choice(outlier_indices,num_outliers,replace=False)

# add a large random value between 50 and 100 to the target variable at the selected indices to create outliers in the target variable.
y_outlier[selected_indices] += np.random.uniform(50, 100, num_outliers)


# Plot the data with outliers and the ideal fit line
# plt.figure(figsize=(12, 6))

# # Scatter plot of the original data with outliers
# plt.scatter(X, y_outlier, alpha=0.4,ec='k', label='Original Data with Outliers')
# plt.plot(X, y_ideal,  linewidth=3, color='g',label='Ideal, noise free data')

# plt.xlabel('Feature (X)')
# plt.ylabel('Target (y)')
# plt.title('')
# plt.legend()
# plt.show()

# Plot the data without the outliers and the ideal fit line
# Enter your code here
plt.figure(figsize=(12, 6))

# Scatter plot of the original data with outliers
# plt.scatter(X, y, alpha=0.4,ec='k', label='Original Data without Outliers')
# plt.plot(X, y_ideal,  linewidth=4, color='g',label='Ideal, noise free data')

# plt.xlabel('Feature (X)')
# plt.ylabel('Target (y)')
# plt.title('')
# plt.legend()
# plt.show()


# Fit Ordinary, Ridge, and Lasso regression models and use them to make predictions on the outlier data
# Fit a simple linear regression model
lin_reg = LinearRegression()
lin_reg.fit(X, y_outlier)
y_outlier_pred_lin = lin_reg.predict(X)

# Fit a ridge regression model (regularization to control large coefficients)
ridge_reg = Ridge(alpha=1)
ridge_reg.fit(X, y_outlier)
y_outlier_pred_ridge = ridge_reg.predict(X)

# Fit a lasso regression model (regularization to control large coefficients)
lasso_reg = Lasso(alpha=.2)
lasso_reg.fit(X, y_outlier)
y_outlier_pred_lasso = lasso_reg.predict(X)

# print the regression ressults
regression_results(y, y_outlier_pred_lin, 'Ordinary')
regression_results(y, y_outlier_pred_ridge, 'Ridge')
regression_results(y, y_outlier_pred_lasso, 'Lasso')


# prit the data and predictions for comparison
plt.figure(figsize=(12, 6))

# Scatter plot of the original data with outliers
plt.scatter(X, y, alpha=0.4,ec='k', label='Original Data')

# Plot the ideal regression line (noise free data)
plt.plot(X, y_ideal,  linewidth=2, color='k',label='Ideal, noise free data')

# Plot predictions from the simple linear regression model
plt.plot(X, y_outlier_pred_lin,  linewidth=5, label='Linear Regression')

# Plot predictions from the ridge regression model
plt.plot(X, y_outlier_pred_ridge, linestyle='--', linewidth=2, label='Ridge Regression')

# Plot predictions from the lasso regression model
# plt.plot(X, y_outlier_pred_lasso,  linewidth=2, label='Lasso Regression')

# plt.xlabel('Feature (X)')
# plt.ylabel('Target (y)')
# plt.title('Comparison of Predictions with Outliers')
# plt.legend()
# plt.show()



# Multiple regression regularization and Lasso feature selction
from sklearn.datasets import make_regression

X, y, ideal_coef = make_regression(n_samples=100, n_features=100, n_informative=10, noise=10, random_state=42, coef=True)

# Get the ideal predictions based on the informative coefficients used in the regression model
ideal_predictions = X @ ideal_coef

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test, ideal_train, ideal_test = train_test_split(X, y, ideal_predictions, test_size=0.3, random_state=42)

# Initialize and fit the linear regression models and use them to predict the target.
lasso = Lasso(alpha=0.1)
ridge = Ridge(alpha=1.0)
linear = LinearRegression()

# Fit the models
lasso.fit(X_train, y_train)
ridge.fit(X_train, y_train)
linear.fit(X_train, y_train)

# Predict on the test set
y_pred_linear = linear.predict(X_test)
y_pred_ridge = ridge.predict(X_test)
y_pred_lasso = lasso.predict(X_test)

# print the regression results
regression_results(y_test, y_pred_linear, 'Ordinary')
regression_results(y_test, y_pred_ridge, 'Ridge')
regression_results(y_test, y_pred_lasso, 'Lasso')


# plot the predictions vs the actual
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)

axes[0,0].scatter(y_test, y_pred_linear, color="red", label="Linear")
axes[0,0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
axes[0,0].set_title("Linear Regression")
axes[0,0].set_xlabel("Actual",)
axes[0,0].set_ylabel("Predicted",)



axes[0,1].scatter(y_test, y_pred_ridge, color="green", label="Ridge")
axes[0,1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
axes[0,1].set_title("Ridge Regression",)
axes[0,1].set_xlabel("Actual",)

axes[0,2].scatter(y_test, y_pred_lasso, color="blue", label="Lasso")
axes[0,2].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--')
axes[0,2].set_title("Lasso Regression",)
axes[0,2].set_xlabel("Actual",)


# Line plots for predictions compared to actual and ideal predictions
axes[1,0].plot(y_test, label="Actual", lw=2)
axes[1,0].plot(y_pred_linear, '--', lw=2, color='red', label="Linear")
axes[1,0].set_title("Linear vs Ideal",)
axes[1,0].legend()
 
axes[1,1].plot(y_test, label="Actual", lw=2)
# axes[1,1].plot(ideal_test, '--', label="Ideal", lw=2, color="purple")
axes[1,1].plot(y_pred_ridge, '--', lw=2, color='green', label="Ridge")
axes[1,1].set_title("Ridge vs Ideal",)
axes[1,1].legend()
 
axes[1,2].plot(y_test, label="Actual", lw=2)
axes[1,2].plot(y_pred_lasso, '--', lw=2, color='blue', label="Lasso")
axes[1,2].set_title("Lasso vs Ideal",)
axes[1,2].legend()
 
plt.tight_layout()
plt.show()

# model coefficients for the three models
linear_coeff = linear.coef_
ridge_coeff = ridge.coef_
lasso_coeff = lasso.coef_

# using lasso as a feature selection method

threshold = 5 # selected by inspection of residuals plot

# Create a dataframe containing the Lasso model and ideal coefficients
feature_importance_df = pd.DataFrame({
    'Lasso Coefficient': lasso_coeff,
    'Ideal Coefficient': ideal_coef
})

# Mark the selected features
feature_importance_df['Feature Selected'] = feature_importance_df['Lasso Coefficient'].abs() > threshold


print("Features Identified as Important by Lasso:")
print(feature_importance_df[feature_importance_df['Feature Selected']])

print("\nNonzero Ideal Coefficient Indices")
print(feature_importance_df[feature_importance_df['Ideal Coefficient']>0])

# use the threshold to select the most important features for use in modelling
important_features = feature_importance_df[feature_importance_df['Feature Selected']].index

# Filter features
X_filtered = X[:, important_features]
print("Shape of the filtered feature set:", X_filtered.shape)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test, ideal_train, ideal_test = train_test_split(X_filtered, y, ideal_predictions, test_size=0.3, random_state=42)

# fit and apply the three models to the selected features
# Initialize the models
lasso = Lasso(alpha=0.1)
ridge = Ridge(alpha=1.0)
linear = LinearRegression()

# Fit the models
lasso.fit(X_train, y_train)
ridge.fit(X_train, y_train)
linear.fit(X_train, y_train)

# Predict on the test set
y_pred_linear = linear.predict(X_test)
y_pred_ridge = ridge.predict(X_test)
y_pred_lasso = lasso.predict(X_test)

regression_results(y_test, y_pred_linear, 'Ordinary')
regression_results(y_test, y_pred_ridge, 'Ridge')
regression_results(y_test, y_pred_lasso, 'Lasso')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split,GridSearchCV,StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

data=load_iris()
X,y=data.data,data.target
labels=data.target_names

# Instantiate a pipeline consisting of StandardScaler, PCA, and KNeighborsClassifier
pipeline=Pipeline([
    ('scaler',StandardScaler()),
    ('pca',PCA(n_components=2)),
    ('knn',KNeighborsClassifier(n_neighbors=5))
])

# split data into training and test set and stratify the target variable
# statify=y  ensures all 3 species appear proportionally in both train and test sets
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

# Fit the pipeline on the training set
# This will sequentially apply the StandardScaler, PCA, and KNeighborsClassifier transformations and fit the model to the training data. 
pipeline.fit(X_train,y_train)

# measure the pipeline accuracy on test data
test_score=pipeline.score(X_test,y_test)
print(f"{test_score:.3f}")

# model prediction
# this  automatically applies the same scaling and PCA to new data before making predictions.This is the main benefit of using  a pipline
y_pred=pipeline.predict(X_test)

# generate a confusion matrix for the knn model and plot it using seaborn
conf_matrix=confusion_matrix(y_test,y_pred)
plt.figure()
sns.heatmap(conf_matrix,annot=True,cmap='Blues',fmt='d',xticklabels=labels,yticklabels=labels)
plt.title('Classification Pipeline Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual') 
plt.tight_layout()   
plt.show()

# Tune hyperparameters using a pipeline within cross-validation grid search
# Instantiate the pipeline
pipeline=Pipeline([
    ('scaler',StandardScaler()),
    ('pca',PCA()),
    ('knn',KNeighborsClassifier())
    ])


# Hyperparameter search grid for numbers of PCA components and KNN neighbors
# there are 6 combinations of hyperparameters to evaluate in this grid search.
# the folds are 5 so 6 *5 means 30 runs.
param_grid = {'pca__n_components': [2, 3],
              'knn__n_neighbors': [3, 5, 7]
             }

# Choose a cross validation method
# To ensure the target is stratified, we can use scikit-learn's StratifiedKFold cross-validation class

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Instantiate GridSearchCV with the pipeline, hyperparameter grid, and cross-validation method
best_model = GridSearchCV(
    estimator=pipeline,   # the pipeline to tune
    param_grid=param_grid, # the combinations to try
    cv=cv,                 # 5-fold stratified cross-validation
    scoring='accuracy',    # judge each combo by accuracy
    verbose=2              # print progress as it runs
)
# After all 30 runs, GridSearchCV compares the average accuracy of each combination and **remembers the best one**. After that, whenever you call `best_model.predict()` or `best_model.score()`, it automatically uses that winning combination.

#Fit the best GridSearchCV model to the training data
best_model.fit(X_train, y_train)

# Evaluate the accuracy of the best model on the test set
test_score = best_model.score(X_test, y_test)
print(f"{test_score:.3f}")

# Plot the confusion matrix for the predictions on the test set
y_pred = best_model.predict(X_test)

# Generate the confusion matrix for KNN
conf_matrix = confusion_matrix(y_test, y_pred)

# Create a single plot for the confusion matrix
plt.figure()
sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='d',
            xticklabels=labels, yticklabels=labels)

# Set the title and labels
plt.title('KNN Classification Testing Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

# Show the plot
plt.tight_layout()
plt.show()
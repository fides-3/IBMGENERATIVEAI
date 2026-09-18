import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split ,cross_val_score,GridSearchCV,StratifiedKFold
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA 
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# Load the dataset
titanic = sns.load_dataset('titanic')
# print(titanic.head())

# print(titanic.count())

# select the most important features
features=['pclass','sex','age','sibsp','parch','fare','class','who','adult_male','alone']
target='survived'

X=titanic[features]

y=titanic[target]

# print(X.value_counts())
# this shows that 38% of the people survived.Due  to this imbalance we shall stratify the data when we split it into training and testing sets and for cross validation.
# print(y.value_counts())

# split the data into training and testing sets
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

# Define preprocessing transformers for numerical and categorical features
# Automatically detect numerical and categorical columns and assign them to separate numeric and categorical features
numerical_features=X.select_dtypes(include=['number']).columns.tolist()
categorical_features=X.select_dtypes(include=['object','category']).columns.tolist()

# Define separate preprocessing pipelines for both feature types
# 
numerical_transformer=Pipeline(steps=[
    # fills missing values(NaN)  with median value
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',StandardScaler()) 
    
     
])
categorical_transformer=Pipeline(steps=[
    # fills missing values(NaN)  with the most frequent value
    ('imputer',SimpleImputer(strategy='most_frequent')),
    # one-hot encode categorical features, creating binary columns for each category. handle_unknown='ignore' ensures that if the test set contains categories not seen during training, it will not raise an error but will instead ignore those categories.
    ('onehot',OneHotEncoder(handle_unknown='ignore'))
])

# Combine the transformers into a single column transformer
# We'll use the sklearn "column transformer" estimator to separately transform the features, which will then concatenate the output as a single feature space, ready for input to a machine learning estimator.
preprocessor=ColumnTransformer(transformers=[
    ('num',numerical_transformer,numerical_features),
    ('cat',categorical_transformer,categorical_features)
])

# Create a model pipeline
pipeline=Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('classifier',RandomForestClassifier(random_state=42))
])

# Define a parameter grid
param_grid={
    'classifier__n_estimators':[50,100],
    'classifier__max_depth':[None,10,20],
    'classifier__min_samples_split':[2,5]
}

# Perform with cross-validation
cv=StratifiedKFold(n_splits=5,shuffle=True)


# train the pipeline model
model=GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring='accuracy',
    verbose=2
)
model.fit(X_train,y_train)

# Get the model predictions from the grid search estimator on the unseen data
y_pred=model.predict(X_test)
print (classification_report(y_test,y_pred))

# plot the confusion matrix
conf_matrix=confusion_matrix(y_test,y_pred)
plt.figure()
sns.heatmap(conf_matrix, annot=True, cmap='Blues', fmt='d')

# Set the title and labels
plt.title('Titanic Classification Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')

# Show the plot
plt.tight_layout()
plt.show()



import tensorflow as tf
import pandas as pd
import numpy as np
import keras
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import Input
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import warnings
warnings.simplefilter('ignore', FutureWarning)

# The dataset is about the compressive strength of different samples of concrete based on the volumes of the different ingredients that were used to make them. Ingredients include:

# Cement
# Blast furnace slag
# Fly ash
# Water
# Superplasticizer
# Coarse aggregate
# Fine aggregate

filepath='https://s3-api.us-geo.objectstorage.softlayer.net/cf-courses-data/CognitiveClass/DL0101EN/labs/data/concrete_data.csv'
concrete_data = pd.read_csv(filepath)

# print the first 5 rows of the dataset
# print(concrete_data.head())

# # check the rows and columns of the dataset
# print(concrete_data.shape)

# check for missing values
# print(concrete_data.describe())

# this looks for rows or columns with NaN values..if present 1...if not 0 and sums them up to give the total number of missing values in the dataset
print(concrete_data.isnull().sum())


# split data into predictors and target
# The target variable in this problem is the concrete sample strength. Therefore, our predictors will be all the other columns.
concrete_data_columns=concrete_data.columns

print(concrete_data_columns)

predictors=concrete_data[concrete_data_columns[concrete_data_columns != 'Strength']] # all columns except strength
target=concrete_data['Strength'] # strength column


# print(predictors.head())
# print(target.head())

# Finally, the last step is to normalize the data by substracting the mean and dividing by the standard deviation. Original value-mean of the feauture/standard deviation of the feature
predictors_norm = (predictors - predictors.mean()) / predictors.std()
print(predictors_norm.head())

# saving the number of predictors to n_cols variable. This will be used later to define the input shape of the model.
n_cols = predictors_norm.shape[1] # number of predictors
print(n_cols)

# build a neural network
def regression_model():

    # create model
    # sequentila is a class used to create a neural network in which layers are arranged one after another
    model=Sequential()

    #  the neural network takes 8 columns as input layer
    model.add(Input(shape=(n_cols, )))

    # A Dense layer is a fully connected neural network layer.
    # This means every neuron in that layer receives information from every neuron or input feature in the previous layer.
    # first hidden layer has 50 neurons and uses the ReLU activation function. The ReLU activation function is used to introduce non-linearity to the model, allowing it to learn complex patterns in the data.
    model.add(Dense(50,activation='relu'))

    # This creates another hidden layer with 50 neurons.
    # But this time, instead of receiving the original eight features directly, it receives the 50 outputs from the first hidden layer
    model.add(Dense(50,activation='relu'))

    # this creates the output layer
    model.add(Dense(1)) # output layer

    # compile model
    # Adam stands for Adaptive Moment Estimation.
    # An optimizer determines how the neural network's weights and biases are updated during training
    model.compile(optimizer='adam',loss='mean_squared_error')
    return model

# Train and Test the Network
# build the model
model=regression_model()

# fit the model
model.fit(predictors_norm, target, validation_split=0.3, epochs=100, verbose=2)



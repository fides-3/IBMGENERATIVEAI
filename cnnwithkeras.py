from keras.models import Sequential
from keras.layers import Dense 
from keras.layers import Input
from keras.utils import to_categorical

# When working with convolutional neural networks in particular, we will need additional packages
# TO add convolutional layers to our model, we will need to import the Conv2D layer from keras.layers.
from keras.layers import Conv2D 

# to add pooling layers
from keras.layers import  MaxPooling2D 

# to flatten data before feeding it into a fully connected layer
from keras.layers import Flatten

# Convolutional Neural Network with One Set of Convolutional and Pooling Layers

# import data
from keras.datasets import mnist

# load data
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# reshape to be[samples][pixels][width][height]
# print(X_train.shape()) outputs 60000,28,28.
# X_train.shape[0]=60000
# 1 represets grayscale images 
# i.e. 1 channel, if it were RGB images, we would have 3 channels
X_train=X_train.reshape(X_train.shape[0],28,28,1).astype('float32')

# normalize pixels to be btn 0 and 1
# normalize training data
X_train=X_train/255

# normalize test data
X_test=X_test/255


# convert target variable into binary categories
y_train=to_categorical(y_train)
y_test=to_categorical(y_test)

num_classes=y_test.shape[1] # number of categories
print(num_classes)

# function to create our model
def convolutional_model():
 

# create model
 model=Sequential()
 model.add(Input(shape=(28,28,1))) # input layer


# A filter is a small matrix that moves across the image to detect patterns.
# You have specified 16 filters, meaning your convolutional layer learns 16 different sets of filter weights
# the filter size is 5*5, meaning each filter is a 5x5 matrix that slides over the input image to detect patterns.
# srides is the movement of the filter across the image. A stride of (1,1) means the filter moves one pixel at a time in both horizontal and vertical directions.
 model.add(Conv2D(16,(5,5),strides=(1,1),activation='relu')) # convolutional layer


# the model examines a 2 by 2 region and keeps the largest value in that region.
# the model moves 2 pixels hoeizontally and 2 vertically at a time
 model.add(MaxPooling2D(pool_size=(2,2),strides=(2,2))) # pooling layer


# The Flatten layer converts multidimensional feature maps into a one-dimensional vector
 model.add(Flatten())
 model.add(Dense(100,activation='relu')) # fully connected layer
 model.add(Dense(num_classes,activation='softmax')) # output layer

    # compile model
 model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy']) 
 return model

    # build the model

model=convolutional_model()

    # fit the model
    # batch_size controls how many training images the model processes before updating its weights, while verbose controls how training progress is displayed.
model.fit(X_train,y_train,validation_data=(X_test,y_test),epochs=10,batch_size=200,verbose=2)

    # evaluate the model
scores=model.evaluate(X_test, y_test, verbose=0)

print("Accuracy:{} \n Error: {}".format(scores[1], 1 - scores[1]))

# cnn with 2 set of convolutional and pooling layers just add Conv2D and MaxPooling2D layers to the model function above. The rest of the code remains the same.

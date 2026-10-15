from keras.layers import Input
from keras.utils import to_categorical
from keras.layers import Dense
from keras.models import Sequential
import matplotlib.pyplot as plt
import keras

#  let's load the MNIST dataset from the Keras library
from keras.datasets import mnist

# read the data
(X_train,y_train),(X_test,y_test)=mnist.load_data()


# this outputs (60000,28,28) 60000 images of 28x28 pixels
print(X_train.shape)    

# Let's visualize the first image in the training set using Matplotlib's scripting layer
plt.imshow(X_train[0])

# With conventional neural networks, we cannot feed in the image as input as is. So we need to flatten the images into one-dimensional vectors, each of size 1 x (28 x 28) = 1 x 784.
num_pixels=X_train.shape[1]*X_train.shape[2] # 28*28=784

print(num_pixels)

X_train = X_train.reshape(X_train.shape[0], num_pixels).astype('float32') # flatten training images
X_test = X_test.reshape(X_test.shape[0], num_pixels).astype('float32') # flatten test images

# Since pixel values can range from 0 to 255, let's normalize the vectors to be between 0 and 1. inputs
X_train = X_train / 255
X_test = X_test / 255

# remember that for classification we need to divide our target variable into categories. We use the to_categorical function from the Keras Utilities package
y_train=to_categorical(y_train)
y_test=to_categorical(y_test)

num_classes=y_test.shape[1] # number of classes
print(num_classes)

def classification_model():

    # create model
    model=Sequential()
    model.add(Input(shape=(num_pixels,))) # input layer
    model.add(Dense(num_pixels,activation='relu')) # hidden layer
    model.add(Dense(100, activation='relu'))
    model.add(Dense(num_classes,activation='softmax')) # output layer

    model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
    return model

 


# Train and Test the Network
model=classification_model()

# fit the model
model.fit(X_train,y_train,validation_data=(X_test,y_test),epochs=10,verbose=2)

# evaluate the model
scores=model.evaluate(X_test,y_test,verbose=0)

print('Accuracy: {}% \n Error: {}'.format(scores[1], 1 - scores[1]))        
model.save('classification_model.keras')
print('model saved and loaded successfully')

pretrained_model = keras.saving.load_model('classification_model.keras')

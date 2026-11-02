# Define sigmoid activation function and its derivative
# Define ReLu activation function and its derivative
# Calculate the Sigmoid and ReLU activations and their derivatives for a range of input values
# Plot the output values

import numpy as np
import matplotlib.pyplot as plt

# define sigmoid function
def sigmoid(z):
    return 1/ (1+np.exp(-z))

# define sigmoid derivative "the sigmoid gradient"
def sigmoid_derivative(z):
    return sigmoid(z)*(1-sigmoid(z))


# define relu fiunction
def relu(z):
    return np.maximum(0,z)

# relu derivative
# where (condition,valu_if_true,value_if_false)
def relu_derivative(z):
    return np.where(z>0,1,0)

# Generate 400 synthetic values between -10 and 10. The gradient would be calculated for each of these values.
z=np.linspace(-10,10,400)


# Next, let's compute the derivatives for Sigmoid and Relu activations and assign the values to sigmoid_grad and relu_grad respectively
sigmoid_grad=sigmoid_derivative(z)
relu_grad=relu_derivative(z)

# Now, let's plot the Sigmoid and ReLU activations and their derivatives
# Plot the activation functions
plt.figure(figsize=(12, 6))

# Plot Sigmoid and its derivative
plt.subplot(1, 2, 1)
plt.plot(z, sigmoid(z), label='Sigmoid Activation', color='b')
plt.plot(z, sigmoid_grad, label="Sigmoid Derivative", color='r', linestyle='--')
plt.title('Sigmoid Activation & Gradient')
plt.xlabel('Input Value (z)')
plt.ylabel('Activation / Gradient')
plt.legend()

# Plot ReLU and its derivative
plt.subplot(1, 2, 2)
plt.plot(z, relu(z), label='ReLU Activation', color='g')
plt.plot(z, relu_grad, label="ReLU Derivative", color='r', linestyle='--')
plt.title('ReLU Activation & Gradient')
plt.xlabel('Input Value (z)')
plt.ylabel('Activation / Gradient')
plt.legend()

plt.tight_layout()
plt.show()


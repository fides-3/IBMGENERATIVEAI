from IPython.display import Image,display

display(Image(url="http://cocl.us/neural_network_example",  width="600"))



import numpy as np
# this generates 6 random numbers from a uniform distribution of 0 and 1
# np.around rounds the numbers to 2 decimal places
weights=np.around(np.random.uniform(size=6),decimals=2)
biases=np.around(np.random.uniform(size=3),decimals=2)
# print(weights)
# print(biases)

# Now that we have the weights and the biases defined for the network, let's compute the output for a given input, 
x_1=0.5
x_2=0.85
print("Input values: x_1=",x_1," x_2=",x_2)

# Let's start by computing the weighted sum of the inputs, at the first node of the hidden layer.
z_11=x_1*weights[0]+x_2*weights[1]+biases[0]
print("Weighted sum at node 1 of hidden layer: z_11={}".format(np.around(z_11,decimals=4)))

z_12=x_1*weights[2]+x_2*weights[3]+biases[1]

print("Weighted sum at node 2 of hidden layer: z_12={}".format(np.around(z_12,decimals=4)))


# Next, assuming a sigmoid activation function, let's compute the activation of the first node,  in the hidden layer.
a_11=1/(1+np.exp(-z_11))
print("Activation at node 1 of hidden layer: a_11={}".format(np.around(a_11,decimals=4)))

a_12=1/(1+np.exp(-z_12))
print("Activation at node 2 of hidden layer: a_12={}".format(np.around(a_12,decimals=4)))

# Now these activations will serve as the inputs to the output layer. So, let's compute the weighted sum of these inputs to the node in the output layer. Assign the value to z_2.
z_2=a_11*weights[4]+a_12*weights[5]+biases[2]
print("Weighted sum at node 1 of output layer: z_2={}".format(np.around(z_2,decimals=4)))

# Finally, let's compute the output of the network as the activation of the node in the output layer. Assign the value to a_2.
a_2=1.0/(1.0+np.exp(-z_2))
print("Activation at node 1 of output layer: a_2={}".format(np.around(a_2,decimals=4)))

